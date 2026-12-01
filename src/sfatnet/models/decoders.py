import torch
import torch.nn as nn
from .encoders import Block


class MultiformantDecoder(nn.Module):
    """Eq. (4): traiettorie di F0,F1,F2 in Hz entro i range fisiologici."""
    def __init__(self, cfg):
        super().__init__()
        self.lin = nn.Linear(cfg.D, 3)
        self.register_buffer("lo", torch.tensor(cfg.f_lo))
        self.register_buffer("hi", torch.tensor(cfg.f_hi))

    def forward(self, z):                                   # (B,L,D) -> (B,L,3)
        return torch.sigmoid(self.lin(z)) * (self.hi - self.lo) + self.lo


class VoicingDecoder(nn.Module):
    """Logit voiced/unvoiced per frame (paper). Gap 2 (num_classes 3): logit per
    0 unvoiced, 1 voiced, 2 silenzio."""
    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.voicing.num_classes
        self.lin = nn.Linear(cfg.D, 1 if self.k == 2 else self.k)

    def forward(self, z):                                   # (B,L,D) -> (B,L) o (B,L,3)
        out = self.lin(z)
        return out.squeeze(-1) if self.k == 2 else out


class SynthesisPredictor(nn.Module):
    """4 blocchi + pooling multi-head Eq. (5) + LayerNorm + Linear."""
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.Sequential(*[Block(cfg.D, cfg.p_heads, cfg.p_head_dim, cfg.mlp_dim)
                                      for _ in range(cfg.p_layers)])
        self.WH = nn.Linear(cfg.D, cfg.pool_heads, bias=False)
        self.head = nn.Sequential(nn.LayerNorm(cfg.D), nn.Linear(cfg.D, 1))

    def forward(self, z):
        z = self.blocks(z)
        w = torch.softmax(torch.logsumexp(self.WH(z), dim=-1), dim=-1)   # (B,L): peso per frame
        pooled = torch.einsum("bl,bld->bd", w, z)
        return self.head(pooled).squeeze(-1), w


def refine_formants(F, v_logit):
    """Azzera i formanti nei frame non voiced: maschera p>=0.5 (paper),
    argmax == 1 con 3 classi (gap 2)."""
    voiced = v_logit.argmax(-1) == 1 if v_logit.ndim == 3 else torch.sigmoid(v_logit) >= 0.5
    return F * voiced.unsqueeze(-1)