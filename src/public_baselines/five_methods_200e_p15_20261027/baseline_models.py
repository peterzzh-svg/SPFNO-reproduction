"""Source-matched Torch ports for GPU execution; validated against Keras builders.

Tensor layouts are explicit. No new backbone blocks or losses are introduced.
"""
import torch
from torch import nn
from torch.nn import functional as F


class SameConv(nn.Conv1d):
    def forward(self, x):
        length=x.shape[-1]; out=(length+self.stride[0]-1)//self.stride[0]
        total=max((out-1)*self.stride[0]+self.kernel_size[0]-length,0)
        return super().forward(F.pad(x,(total//2,total-total//2)))


class GBlock(nn.Module):
    def __init__(self, ci, ti, co, to):
        super().__init__()
        self.act=SameConv(ci,co,3)
        self.gate=SameConv(ci,co,3)
        self.alpha=nn.Parameter(torch.zeros(1,co,ti))
        self.norm=nn.InstanceNorm1d(co,eps=1e-3,affine=True,track_running_stats=False)
        self.time=nn.Linear(ti,to)
    def forward(self,x):
        a=self.act(x); a=F.relu(a)-self.alpha*F.relu(-a)
        return self.time(self.norm(a)*torch.sigmoid(self.gate(x)))


class GCAEC(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.enc=nn.ModuleList([GBlock(14,1000,16,100),GBlock(16,100,16,50),
                                GBlock(16,50,16,25),GBlock(16,25,16,10)])
        self.emb=nn.Linear(160,2); self.cls=nn.Linear(2,k)
        self.dec=nn.ModuleList([GBlock(16,10,16,25),GBlock(16,25,16,50),
                                GBlock(16,50,16,100),GBlock(16,100,14,1000)])
    def forward(self,x):
        # Input and reconstruction NTC. Keras flatten is time-major.
        z=x.transpose(1,2)
        for b in self.enc:z=b(z)
        logits=self.cls(self.emb(z.transpose(1,2).flatten(1)))
        for b in self.dec:z=b(z)
        return logits,z.transpose(1,2)


class SameConv2d(nn.Conv2d):
    def forward(self,x):
        l=x.shape[-1]; s=self.stride[-1]; k=self.kernel_size[-1]
        total=max(((l+s-1)//s-1)*s+k-l,0)
        return super().forward(F.pad(x,(total//2,total-total//2,0,0)))


class CNNKH(nn.Module):
    def __init__(self,k):
        super().__init__(); self.blocks=nn.ModuleList();ci=1
        for co,w,s in [(64,5,1),(32,5,5),(64,5,5),(32,2,2),(32,2,2)]:
            self.blocks.append(nn.Sequential(SameConv2d(ci,co,(1,w),stride=(1,s)),
                nn.BatchNorm2d(co,eps=1e-3,momentum=.01),nn.ReLU()));ci=co
        self.fc=nn.Linear(14*10*32,512);self.bottleneck=nn.Linear(512,k);self.cls=nn.Linear(k,k)
    def forward(self,x):
        z=x.transpose(1,2).unsqueeze(1) # N,1,C,T
        for b in self.blocks:z=b(z)
        z=z.permute(0,2,3,1).flatten(1)
        return self.cls(F.relu(self.bottleneck(F.relu(self.fc(z)))))


class SameDeconv(nn.ConvTranspose1d):
    def forward(self,x):
        n=x.shape[-1]*self.stride[0]
        z=super().forward(x);left=(self.kernel_size[0]-self.stride[0])//2
        return z[:,:,left:left+n]


class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1=SameConv(8,32,7,stride=2);self.c2=SameConv(32,16,7,stride=2)
        self.d1=SameDeconv(16,16,7,stride=2);self.d2=SameDeconv(16,32,7,stride=2)
        self.d3=SameDeconv(32,8,7);self.drop=nn.Dropout(.2)
    def forward(self,x):
        z=x.transpose(1,2)
        z=F.relu(self.c2(self.drop(F.relu(self.c1(z)))))
        z=F.relu(self.d2(self.drop(F.relu(self.d1(z)))))
        return self.d3(z).transpose(1,2)


class InceptionModule(nn.Module):
    def __init__(self,ci):
        super().__init__()
        self.bottleneck=SameConv(ci,32,1,bias=False) if ci>1 else nn.Identity()
        self.convs=nn.ModuleList([SameConv(32 if ci>1 else ci,32,k,bias=False) for k in (40,20,10)])
        self.poolconv=SameConv(ci,32,1,bias=False)
        self.bn=nn.BatchNorm1d(128,eps=1e-3,momentum=.01)
    def forward(self,x):
        b=self.bottleneck(x)
        z=torch.cat([c(b) for c in self.convs]+[self.poolconv(F.max_pool1d(x,3,stride=1,padding=1))],1)
        return F.relu(self.bn(z))


class ESPInception(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList([InceptionModule(1 if i==0 else 128) for i in range(6)])
        self.shortcuts=nn.ModuleList([nn.Sequential(SameConv(1 if i==0 else 128,128,1,bias=False),
                                        nn.BatchNorm1d(128,eps=1e-3,momentum=.01)) for i in range(2)])
        self.cls=nn.Linear(128,5)
    def forward(self,x):
        z=x.transpose(1,2);r=z
        for i,b in enumerate(self.blocks):
            z=b(z)
            if i%3==2:z=F.relu(z+self.shortcuts[i//3](r));r=z
        return self.cls(z.mean(-1))


def make_model(dataset,method,k=5):
    constructors={'GCAEC':lambda:GCAEC(k),'CNNKH':lambda:CNNKH(k),'ConvAE':ConvAE}
    if method in constructors or (method=='InceptionTime' and dataset=='ESPset'):
        model=constructors[method]() if method in constructors else ESPInception()
        # Keras author models use Glorot kernels, zero biases and BN gamma=1.
        def init(m):
            if isinstance(m,(nn.Conv1d,nn.Conv2d,nn.ConvTranspose1d,nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:nn.init.zeros_(m.bias)
        model.apply(init)
        return model
    if method in ['InceptionTime','LSTMFCN'] and dataset=='Cranfield':
        if method=='InceptionTime':
            from tsai.models.InceptionTime import InceptionTime
            return InceptionTime(c_in=1,c_out=13)
        from tsai.models.RNN_FCN import LSTM_FCN
        return LSTM_FCN(c_in=1,c_out=13,seq_len=400)
    raise ValueError((dataset,method))
