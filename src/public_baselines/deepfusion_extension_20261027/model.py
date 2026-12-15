"""Independent reconstruction of Diagnostic-Feature-Guided Deep Fusion, IEEE11636162."""
import torch
from torch import nn

class DeepFusion(nn.Module):
    def __init__(self,length=6100,classes=5):
        super().__init__();self.length=length
        layers=[];previous=1
        for width,kernel in [(32,7),(64,5),(128,3)]:
            layers.extend([nn.Conv1d(previous,width,kernel,padding=kernel//2),nn.BatchNorm1d(width),nn.GELU(),nn.MaxPool1d(2)])
            previous=width
        self.cnn=nn.Sequential(*layers)
        self.lstm=nn.LSTM(128,128,num_layers=1,bidirectional=True,batch_first=True)
        self.attention=nn.Sequential(nn.Linear(256,64),nn.Tanh(),nn.Linear(64,1,bias=False))
        self.spectrum_projection=nn.Linear(256,128)
        self.diagnostic=nn.Sequential(nn.Linear(31,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2))
        self.gate=nn.Linear(256,2)
        self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(128,classes))
    def forward(self,x):
        assert x.ndim==3 and x.shape[1]==self.length+31 and x.shape[2]==1
        signal=x[:,:self.length].transpose(1,2);features=x[:,self.length:,0]
        seq=self.cnn(signal).transpose(1,2);seq,_=self.lstm(seq)
        attention=self.attention(seq).softmax(dim=1)
        a=self.spectrum_projection((attention*seq).sum(dim=1));b=self.diagnostic(features)
        w=self.gate(torch.cat([a,b],dim=1)).softmax(dim=1)
        fused=w[:,:1]*a+w[:,1:]*b
        return self.classifier(fused)
