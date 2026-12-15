"""Frozen MOMENT + freshly initialized patchwise linear reconstruction head.

No pretrained checkpoint is bundled. Requires the downloaded official embed API.
"""
import torch
from torch import nn


class FrozenMomentLinearHead(nn.Module):
    def __init__(self, backbone, d_model):
        super().__init__()
        if backbone.patch_len != 8:
            raise ValueError('This protocol requires patch length 8')
        self.backbone = backbone.requires_grad_(False).eval()
        self.head = nn.Linear(d_model, 8)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x, mask):
        # x [B,8,512]; only last64 points valid. Padding never contributes loss.
        if x.ndim != 3 or x.shape[1:] != (8, 512) or mask.shape != (x.shape[0], 512):
            raise ValueError('Expected Bx8x512 and Bx512 mask')
        if not torch.all(mask[:, :448] == 0) or not torch.all(mask[:, 448:] == 1):
            raise ValueError('Expected exactly 64 valid observations at the end')
        self.backbone.eval()
        with torch.no_grad():
            emb = self.backbone.embed(x_enc=x, input_mask=mask, reduction='none').embeddings
        if emb.shape[:3] != (x.shape[0], 8, 64):
            raise ValueError('Expected unpooled BxCxPxD embeddings')
        pred = self.head(emb).flatten(start_dim=2)
        # Use the same call's RevIN statistics immediately. Caching embeddings
        # requires caching their matching statistics as well.
        pred = self.backbone.normalizer(x=pred, mode='denorm')
        return pred[:, :, -64:].transpose(1, 2)  # B,64,8
