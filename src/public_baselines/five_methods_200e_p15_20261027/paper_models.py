"""MantisV2 signal-encoder adapter with a batch-normalized linear classification head."""
import torch
from torch import nn
from torch.nn import functional as F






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
