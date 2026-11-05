import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn


def sinusoidal_pe(L, D):
    pos = torch.arange(L).unsqueeze(1)
    div = torch.exp(torch.arange(0, D, 2) * (-math.log(10000.0) / D))
    pe = torch.zeros(L, D)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class Block(nn.Module):
    """Pre-LN: LN -> MSA -> residuo, LN -> MLP -> residuo (standard [14])."""
    def __init__(self, dim, heads, head_dim, mlp_dim):
        super().__init__()
        inner = heads * head_dim                 # 8x64=512 (encoder), 6x64=384 (predictor)
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * inner), nn.Linear(inner, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))

    def forward(self, x):
        B, L, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        a = Fn.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, -1))
        return x + self.mlp(self.n2(x))


class Encoder(nn.Module):
    """E_X / E_Phi: proiezione lineare dei token a R^{L x D} + 8 blocchi."""
    def __init__(self, cfg):
        super().__init__()
        self.inp = nn.Linear(cfg.M, cfg.D)
        self.register_buffer("pe", sinusoidal_pe(cfg.L, cfg.D))
        self.blocks = nn.Sequential(*[Block(cfg.D, cfg.enc_heads, cfg.enc_head_dim, cfg.mlp_dim)
                                      for _ in range(cfg.enc_layers)])

    def forward(self, t):
        return self.blocks(self.inp(t) + self.pe)