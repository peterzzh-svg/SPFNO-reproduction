"""Independent paper-based models. Implementation assumptions: REPRODUCTION_NOTES.md."""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F

class SiameseEncoder(nn.Module):
    def __init__(self,features=7):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(features,64),nn.ReLU(),nn.Dropout(.15),
            nn.Linear(64,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,16))
    def forward(self,x):return F.normalize(self.net(x),dim=-1)

class SpectralViT(nn.Module):
    def __init__(self,length=6100,dim=512,depth=12,heads=8,projection=1024):
        super().__init__();self.patch=64;self.tokens=math.ceil(length/64)
        self.embed=nn.Linear(64,dim);self.position=nn.Parameter(torch.randn(1,self.tokens,dim)*.02)
        self.mask_token=nn.Parameter(torch.zeros(1,1,dim))
        layer=nn.TransformerEncoderLayer(dim,heads,dim*4,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.blocks=nn.TransformerEncoder(layer,depth,enable_nested_tensor=False);self.norm=nn.LayerNorm(dim)
        self.proj=nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.utils.parametrizations.weight_norm(nn.Linear(dim,projection,bias=False)))
        self.decoder=nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Linear(dim,64))
    def patchify(self,x):
        x=x.squeeze(-1);return F.pad(x,(0,self.tokens*64-x.shape[-1])).reshape(len(x),self.tokens,64)
    def forward(self,x,mask=None):
        p=self.patchify(x);z=self.embed(p)
        if mask is not None:z=torch.where(mask[...,None],self.mask_token,z)
        z=self.norm(self.blocks(z+self.position));emb=z.mean(1)
        return emb,self.proj(emb),self.decoder(z)

def spectral_view(x,global_view=True):
    # Crop stays at its original frequency coordinates, no stretch/circular reindexing of the crop.
    b,t,c=x.shape;z=torch.zeros_like(x)
    for i in range(b):
        frac=float(torch.empty(()).uniform_(.9,1.) if global_view else torch.empty(()).uniform_(.2,.4))
        width=max(1,int(t*frac));start=int(torch.randint(max(1,t-width+1),(1,)))
        z[i,start:start+width]=x[i,start:start+width]
    if global_view:
        z*=torch.empty((b,1,1),device=x.device).uniform_(.9,1.1)
        shift=int(torch.randint(-3,4,(1,)));z=torch.roll(z,shift,1)
        width=max(1,int(t*.01));start=int(torch.randint(t-width+1,(1,)));z[:,start:start+width]=0
        if bool(torch.rand(())<.5):z=F.avg_pool1d(z.transpose(1,2),3,stride=1,padding=1).transpose(1,2)
        # Jitter only around the two known harmonics in the cropped spectrum.
        for center in [3002-100,6005-100]:
            a=max(0,center-61);e=min(t,center+62)
            if a<e:z[:,a:e]+=torch.randn_like(z[:,a:e])*.01*x.std(1,keepdim=True)
    return z

def harmonic_mask(model,batch,device):
    pos=torch.arange(model.tokens,device=device)*64+32
    distance=torch.minimum((pos-(3002-100)).abs(),(pos-(6005-100)).abs())
    # Paper omits numerical regional rates. Fixed explicit reconstruction assumptions.
    probs=torch.where(distance<64,.15,torch.where(distance<192,.4,.65))
    probs=(probs*.6/probs.mean()).clamp(max=.95)
    mask=torch.rand((batch,model.tokens),device=device)<probs
    mask[:, -1]=True
    return mask

class HAMCP(nn.Module):
    def __init__(self,length=6100,small=False):
        super().__init__();self.student=SpectralViT(length,64 if small else 512,2 if small else 12,4 if small else 8,128 if small else 1024)
        self.teacher=copy.deepcopy(self.student).eval()
        for p in self.teacher.parameters():p.requires_grad=False
        self.register_buffer('center',torch.zeros(1,128 if small else 1024))
    def objective(self,x,small=False):
        views=[spectral_view(x,True) for _ in range(2)]+[spectral_view(x,False) for _ in range(1 if small else 6)]
        self.teacher.eval()
        with torch.no_grad():
            tl=[self.teacher(v)[1] for v in views[:2]]
            target=[((a-self.center)/.04).softmax(-1) for a in tl]
        sl=[self.student(v)[1] for v in views];ls=[]
        for i,p in enumerate(target):
            for j,s in enumerate(sl):
                if i!=j:ls.append(-(p*F.log_softmax(s/.1,-1)).sum(-1).mean())
        mask=harmonic_mask(self.student,len(x),x.device)
        _,_,reconstruction=self.student(views[0],mask)
        expected=self.student.patchify(views[0]);valid=torch.arange(self.student.tokens*64,device=x.device).reshape(self.student.tokens,64)<x.shape[1]
        eligible=mask[...,None]&valid[None]
        rec=(reconstruction-expected).abs()[eligible].mean()
        return torch.stack(ls).mean()+rec,torch.cat(tl).mean(0,keepdim=True).detach()
    @torch.no_grad()
    def update_teacher(self,momentum,center):
        for a,b in zip(self.teacher.parameters(),self.student.parameters()):a.mul_(momentum).add_(b,alpha=1-momentum)
        self.center.mul_(.9).add_(center,alpha=.1)

class MantisClassifier(nn.Module):
    def __init__(self,backbone,channels,classes,frozen=False):
        super().__init__();self.backbone=backbone;self.frozen=frozen
        self.head=nn.Sequential(nn.BatchNorm1d(channels*backbone.hidden_dim),nn.Linear(channels*backbone.hidden_dim,classes))
        # The author's projection head is not used in classification; retain it in checkpoint but not optimizer.
        for p in backbone.parameters():p.requires_grad=not frozen
        for p in backbone.prj.parameters():p.requires_grad=False
        if frozen:self.backbone.eval()
    def train(self,mode=True):
        super().train(mode)
        if self.frozen:self.backbone.eval()
        return self
    def encode(self,x):
        x=F.interpolate(x.transpose(1,2),size=512,mode='linear',align_corners=False)
        if self.frozen:
            with torch.no_grad():return torch.cat([self.backbone(x[:,i:i+1]) for i in range(x.shape[1])],-1)
        return torch.cat([self.backbone(x[:,i:i+1]) for i in range(x.shape[1])],-1)
    def forward(self,x):return self.head(self.encode(x))
