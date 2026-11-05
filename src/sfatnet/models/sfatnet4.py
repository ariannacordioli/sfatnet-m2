import torch
import torch.nn as nn
from ..data.preprocessing import stft_features
from .encoders import Encoder
from .decoders import MultiformantDecoder, VoicingDecoder, SynthesisPredictor


class SFATNet4(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.enc_x, self.enc_p = Encoder(cfg), Encoder(cfg)      # magnitudo, fase
        self.fuse = nn.Linear(2 * cfg.D, cfg.D)                  # Eq. (3)
        self.F_dec, self.V_dec = MultiformantDecoder(cfg), VoicingDecoder(cfg)
        self.P = SynthesisPredictor(cfg)

    def forward(self, wav):
        X, Phi = stft_features(wav, self.cfg)
        z = self.fuse(torch.cat([self.enc_x(X), self.enc_p(Phi)], dim=-1))
        y_logit, w = self.P(z)
        return {"y_logit": y_logit, "F": self.F_dec(z), "v_logit": self.V_dec(z), "w": w}