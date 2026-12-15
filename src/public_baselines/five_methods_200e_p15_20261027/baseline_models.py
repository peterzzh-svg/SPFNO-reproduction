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














def make_model(dataset,method,k=13):
    if dataset=='Cranfield' and method=='InceptionTime':
        from tsai.models.InceptionTime import InceptionTime
        return InceptionTime(c_in=1,c_out=k)
    if dataset=='ZeMA' and method=='GCAEC':return GCAEC(k)
    raise ValueError((dataset,method))
