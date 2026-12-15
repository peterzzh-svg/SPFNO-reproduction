"""Open-vocabulary similarity head: no learned C-way classification layer.

FNO pooled h -> projected normalized z; Qwen static text embeddings -> normalized
class prototypes. Inference uses cos(z, prototype), never gold test labels.
The original user's only positive rule applies to each distinct batch position:
  y_i == y_j and i != j -> positive, otherwise negative.
"""
import torch
from torch import nn
from torch.nn import functional as F
from fno_semantic.semantic import MultiPositiveICon


def make_class_prototypes(vectors, class_ids, n_classes=None):
    """L2-normalize each text, mean texts within class, L2-normalize class mean.

    Each class contributes ONE prototype to inference irrespective of number of
    available descriptions. Allows any contiguous class bank including NEW classes.
    """
    if vectors.ndim != 2 or class_ids.ndim != 1 or len(vectors) != len(class_ids):
        raise ValueError('bad text vector/class ID shapes')
    if not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) < 1e-9).any():
        raise ValueError('invalid or zero text vectors')
    if class_ids.dtype != torch.long or class_ids.device != vectors.device:
        raise ValueError('class IDs must be torch.long on vector device')
    if n_classes is None:
        n_classes = int(class_ids.max().item()) + 1
    if sorted(set(class_ids.tolist())) != list(range(n_classes)):
        raise ValueError('text class IDs must be contiguous from zero')
    t = F.normalize(vectors.detach(), dim=-1)
    proto=[]
    for c in range(n_classes):
        r=t[class_ids==c].mean(0)
        if r.norm() < 1e-9:
            raise ValueError(f'class {c} descriptions cancel out')
        proto.append(r)
    return F.normalize(torch.stack(proto, dim=0),dim=-1)


def _kl_supervised(logits, positive, valid=None, alpha=0.2):
    """Mean KL(p || q), p=(1-alpha)Unif(pos)+alpha Unif(valid)."""
    if not (0 <= alpha < 1): raise ValueError('alpha out of [0,1)')
    if valid is None: valid=torch.ones_like(positive,dtype=torch.bool)
    if not positive.any(dim=1).all(): raise ValueError('missing positives')
    if not ((~positive) | valid).all(): raise ValueError('positive excluded from candidates')
    p=(1-alpha)*positive.float()/positive.sum(1,keepdim=True)
    p=p+alpha*valid.float()/valid.sum(1,keepdim=True)
    p=p.detach()
    log_q=F.log_softmax(logits.masked_fill(~valid,float('-inf')),dim=-1)
    log_q=log_q.masked_fill(~valid,0.)
    log_p=torch.where(p>0,torch.log(p.clamp_min(1e-30)),torch.zeros_like(p))
    value=(p*(log_p-log_q)).sum(1).mean()
    if not torch.isfinite(value):raise ValueError('nonfinite I-Con')
    return value


class CLIPICon(nn.Module):
    """FNO->Qwen embedding space, MULTI-positive I-Con, no CE classifier.

    objective='mixed': EXACT preceding v1.3 mixed-candidate MultiPositiveICon.
    objective='symmetric': 0.5 * (mixed signal anchors + text->signal anchors),
        adding CLIP-like reverse alignment while retaining same label-only
        positive definition. Never uses device, load, recording or parent IDs.
    """
    def __init__(self,fno_dim=1536,embedding_dim=1024):
        super().__init__()
        self.mixed=MultiPositiveICon(fno_dim,embedding_dim)

    @property
    def proj(self):return self.mixed.proj

    def encode_signal(self,h):return F.normalize(self.proj(h),dim=-1)

    def cosine_logits(self,h,vectors,class_ids, n_classes=None,temperature=0.07):
        if temperature <= 0:raise ValueError('temperature must be positive')
        prototypes=make_class_prototypes(vectors,class_ids,n_classes)
        z=self.encode_signal(h)
        return z@prototypes.T / temperature

    def forward(self,h,labels,text_vectors,class_ids,
                temperature=0.07,alpha=0.2,objective='symmetric'):
        if objective not in ('mixed','symmetric'):
            raise ValueError('objective must be mixed or symmetric')
        mixed=self.mixed(h,labels,text_vectors,class_ids,temperature=temperature,alpha=alpha)
        if objective=='mixed':return mixed
        # Text->signal reverse direction: each class text is a separate anchor.
        # Classes absent in a batch are skipped (not treated as negative-only
        # anchors); all same-class signal positions are valid positives.
        z=self.encode_signal(h)
        text=F.normalize(text_vectors.detach(),dim=-1)
        positives=class_ids[:,None]==labels[None,:]
        rows=positives.any(1)
        if not rows.any():raise RuntimeError('no text anchor has a positive signal')
        reverse=_kl_supervised((text[rows]@z.T)/temperature,positives[rows],alpha=alpha)
        return (mixed+reverse)*.5
