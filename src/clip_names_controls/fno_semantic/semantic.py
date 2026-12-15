"""Frozen text prototypes and FNO-side projection; no inference-time GT labels."""
import torch
from torch import nn
from torch.nn import functional as F

class SemanticHead(nn.Module):
    def __init__(self, fno_dim=1536, embedding_dim=1024):
        super().__init__()
        self.proj=nn.Linear(fno_dim,embedding_dim)
    def forward(self, h, text_vectors, class_ids, temperature=0.07):
        """Grouped multi-positive prototype InfoNCE.

        For a class with K descriptions, its logit is the log-mean-exp similarity
        across its K independent text descriptions. One per class -> prototype CE.
        Every class receives one normalized group logit, so class prompt count
        does not unintentionally reweight the classification prior.
        """
        if not (0 < temperature <= 1):raise ValueError('temperature must be in (0,1]')
        z=F.normalize(self.proj(h),dim=-1)
        t=F.normalize(text_vectors,dim=-1)
        sim=z@t.T/temperature
        n=int(class_ids.max().item())+1
        logits=[]
        for c in range(n):
            v=sim[:,class_ids==c]
            if v.shape[1]==0:raise ValueError(f'missing descriptions for class {c}')
            logits.append(torch.logsumexp(v,dim=1)-torch.log(v.new_tensor(float(v.shape[1]))))
        return torch.stack(logits,dim=-1)


class MultiPositiveICon(nn.Module):
    """Label-supervised, multi-positive I-Con over signals + frozen text definitions.

    For every signal anchor i, candidates are:
      (a) every OTHER entry in the SAME PHYSICAL batch, excluding ONLY diagonal i==j;
      (b) every Qwen class-definition embedding (frozen).
    ALL same-label entries are positives, including cycles from the same Cranfield
    parent record and duplicates present at distinct batch positions. Domain,
    device, recording and cycle identifiers NEVER affect the sign of a pair.
    Different-label candidates are negatives with uniform I-Con smoothing
    (not hard-zero target probability).

    This is an application/extension of I-Con, not an exact implementation of
    the one-to-one sketch/photo pair supervision of BMVC 2025 SketchScape.
    """
    def __init__(self, fno_dim=1536, embedding_dim=1024):
        super().__init__()
        self.proj = nn.Linear(fno_dim, embedding_dim)

    def forward(self, h, labels, text_vectors, class_ids,
                temperature=0.07, alpha=0.2):
        if not (0.0 <= alpha < 1.0):
            raise ValueError('alpha must satisfy 0 <= alpha < 1')
        if not (0.0 < temperature <= 1.0):
            raise ValueError('temperature must satisfy 0 < temperature <= 1')
        if h.ndim != 2 or labels.ndim != 1 or len(h) != len(labels):
            raise ValueError('bad signal/features/label shape')
        if text_vectors.ndim != 2 or len(text_vectors) != len(class_ids):
            raise ValueError('bad text vector/class id shape')
        if h.shape[0] < 1 or text_vectors.shape[0] < 1:
            raise ValueError('empty batch or text bank')
        if labels.device != h.device or text_vectors.device != h.device or class_ids.device != h.device:
            raise ValueError('all tensors must be on same device')
        if not torch.isin(labels, class_ids).all():
            raise ValueError('at least one anchor label lacks a text positive')

        z = F.normalize(self.proj(h), dim=-1)
        text = F.normalize(text_vectors.detach(), dim=-1)
        b = h.size(0)

        # Signal-to-signal logits [B,B] and signal-to-text logits [B,T].
        ss_logits = (z @ z.T) / temperature
        st_logits = (z @ text.T) / temperature
        logits = torch.cat([ss_logits, st_logits], dim=1)

        valid_signal = ~torch.eye(b, dtype=torch.bool, device=h.device)
        valid_signal = valid_signal.expand(b, b).clone()

        positive_signal = valid_signal & (labels[:,None] == labels[None,:])
        positive_text = labels[:,None] == class_ids[None,:]
        all_valid = torch.cat([
            valid_signal,
            torch.ones((b,len(class_ids)), dtype=torch.bool, device=h.device)
        ], dim=1)
        all_positive = torch.cat([positive_signal, positive_text], dim=1)
        if not torch.all(all_positive.any(dim=1)):
            raise RuntimeError('sample with zero positives (text cache incomplete)')

        # Generalized BMVC I-Con target:
        # (1-alpha) * uniform over ALL valid same-class positive candidates,
        # + alpha * uniform over ALL valid candidates, including negative ones.
        p = (1.-alpha)*(all_positive.float()/all_positive.sum(1,keepdim=True).float())
        p += alpha*(all_valid.float()/all_valid.sum(1,keepdim=True).float())
        p = p.detach()
        log_q = F.log_softmax(logits.masked_fill(~all_valid,float('-inf')),dim=1)
        # Avoid 0 * (-inf) in BOTH forward and backward passes.
        log_q = log_q.masked_fill(~all_valid, 0.)
        log_p = torch.where(p > 0,p.clamp_min(1e-30).log(),torch.zeros_like(p))
        kl = p * (log_p - log_q)
        result = kl.sum(dim=1).mean()
        if not torch.isfinite(result):
            raise RuntimeError('nonfinite MultiPositiveICon loss')
        return result
