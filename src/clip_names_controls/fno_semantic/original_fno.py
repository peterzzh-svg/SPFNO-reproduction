"""Only ORIGINAL FNO, adapted from code/fno/source/src/models.py in 2026-10-27 audit.

Parameter module keys and mathematical forwards of the audited original FNO
are preserved. No U-shaped operators or extra positional encoding.
"""
import torch
from torch import nn
from torch.nn import functional as F


def cached_coordinate_grid(owner, x):
    n = x.shape[-1]
    c = getattr(owner, '_constant_coordinate_grid', None)
    if c is None or c.device != x.device or c.dtype != x.dtype or c.numel() != n:
        c = torch.linspace(-1., 1., n, device=x.device, dtype=x.dtype)
        owner._constant_coordinate_grid = c
    return c.view(1,1,n).expand(x.shape[0],-1,-1)

class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.modes = modes
        scale = (in_channels*out_channels)**-0.5
        r = torch.randn(in_channels,out_channels,modes)*scale
        im = torch.randn(in_channels,out_channels,modes)*scale
        self.weight = nn.Parameter(torch.complex(r, im))
    def forward(self,x):
        n=x.shape[-1]
        ft=torch.fft.rfft(x,dim=-1,norm='ortho')
        m=min(self.modes,ft.shape[-1])
        out=torch.zeros(x.shape[0],self.weight.shape[1],ft.shape[-1],dtype=ft.dtype,device=ft.device)
        out[...,:m]=torch.einsum('bim,iom->bom',ft[...,:m],self.weight[...,:m])
        return torch.fft.irfft(out,n=n,dim=-1,norm='ortho')

class FNOBlock(nn.Module):
    def __init__(self,width,modes):
        super().__init__()
        self.spectral=SpectralConv1d(width,width,modes)
        self.pointwise=nn.Conv1d(width,width,1)
        self.local=nn.Conv1d(width,width,3,padding=1,groups=width)
        self.act=nn.GELU()
    def forward(self,x):
        return self.act(self.spectral(x)+self.pointwise(x)+self.local(x))

# Copy of audited deterministic pooling backward; avoiding nondeterministic CUDA grad.
def _bounds(i,n,k):
    return i*n//k, ((i+1)*n+k-1)//k
class _AdaptiveAvg(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,k):
        ctx.shape=x.shape;ctx.k=k
        return F.adaptive_avg_pool1d(x,k)
    @staticmethod
    def backward(ctx,go):
        gi=go.new_zeros(ctx.shape)
        for i in range(ctx.k):
            a,b=_bounds(i,ctx.shape[-1],ctx.k)
            gi[...,a:b].add_(go[...,i:i+1]/(b-a))
        return gi,None
class _AdaptiveMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,k):
        ctx.shape=x.shape;ctx.k=k
        v,ix=F.adaptive_max_pool1d(x,k,return_indices=True)
        ctx.save_for_backward(ix)
        return v
    @staticmethod
    def backward(ctx,go):
        (ix,)=ctx.saved_tensors
        gi=go.new_zeros(ctx.shape)
        for i in range(ctx.k):
            a,b=_bounds(i,ctx.shape[-1],ctx.k)
            positions=torch.arange(a,b,device=ix.device)
            val=torch.where(positions==ix[...,i:i+1],go[...,i:i+1],0.)
            gi[...,a:b].add_(val)
        return gi,None

class FNOBackbone(nn.Module):
    def __init__(self,width=64,modes=128,depth=4,readout_bins=12):
        super().__init__()
        self.lift=nn.Conv1d(2,width,1)
        self.layers=nn.ModuleList([FNOBlock(width,modes) for _ in range(depth)])
        self.readout_bins=readout_bins
        self.out_dim=width*2*readout_bins
    def forward(self,x):
        coords=cached_coordinate_grid(self,x)
        h=self.lift(torch.cat((x.unsqueeze(1),coords),1))
        for layer in self.layers:
            h=h+layer(h)*.5
        return self.pool(h)
    def pool(self,h):
        a=_AdaptiveAvg.apply(h,self.readout_bins)
        m=_AdaptiveMax.apply(h,self.readout_bins)
        return torch.cat((a,m),dim=1).flatten(1)

class SpectrumClassifier(nn.Module):
    """Key-compatible original audited SpectrumClassifier('fno')."""
    def __init__(self,classes):
        super().__init__()
        self.model_name='fno'
        self.backbone=FNOBackbone()
        self.harmonic=None
        self.head=nn.Sequential(nn.Linear(1536,128),nn.GELU(),nn.Dropout(.20),nn.Linear(128,classes))
        self.position_encoding_config=None
    def forward(self,x):
        if x.ndim!=2 or x.shape[1]!=6100:raise ValueError('expected ESPset [B,6100]')
        return self.head(self.backbone(x))

class MainFNO(nn.Module):
    """Matches audited production MainFNO('fno',dataset,channels,classes) state keys.

    Input [B,L,C], ESPset 6100x1; ZeMA 1000x14; Cranfield 400x1.
    Coordinates exactly torch.linspace(-1,1,L), NOT physical order/time.
    """
    def __init__(self,dataset,channels,classes):
        super().__init__()
        if dataset not in {'ESPset','ZeMA','Cranfield'}:raise ValueError(dataset)
        self.dataset=dataset
        self.expected_length={'ESPset':6100,'ZeMA':1000,'Cranfield':400}[dataset]
        self.original=SpectrumClassifier(classes)
        if channels!=1:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed()+9173)
                lift=nn.Conv1d(channels+1,64,1)
            self.original.backbone.lift=lift
        self.channels=channels
    def features(self,x):
        if x.ndim!=3 or x.shape[1]!=self.expected_length or x.shape[2]!=self.channels:
            raise ValueError(f'{self.dataset} expected [B,{self.expected_length},{self.channels}], got {tuple(x.shape)}')
        if self.dataset=='ESPset':
            return self.original.backbone(x[:,:,0])
        b=self.original.backbone
        q=cached_coordinate_grid(b,x[:,:,0])
        h=b.lift(torch.cat((x.transpose(1,2),q),1))
        for layer in b.layers:h=h+.5*layer(h)
        return b.pool(h)
    def logits_from_features(self,h):return self.original.head(h)
    def forward(self,x):return self.logits_from_features(self.features(x))
