import warnings
warnings.filterwarnings("ignore", message=".*less than two periods.*")
import numpy as np
import librosa
import parselmouth
import torch


def extract_labels(x, cfg):
    """Ground truth per-frame allineato ai frame STFT (center=False).
    F: (L,3) float32 [F0,F1,F2] in Hz (NaN se non definito); V: (L,) bool voiced."""
    f0, _, _ = librosa.pyin(x, fmin=cfg.f_lo[0], fmax=cfg.f_hi[0], sr=cfg.sr,
                            frame_length=cfg.n_fft, hop_length=cfg.hop, center=False)
    assert len(f0) == cfg.L
    V = ~np.isnan(f0)                                   # F0 valido => voiced

    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=cfg.sr)
    fm = snd.to_formant_burg(time_step=cfg.hop / cfg.sr, window_length=cfg.n_fft / cfg.sr)
    t = (np.arange(cfg.L) * cfg.hop + cfg.n_fft / 2) / cfg.sr    # centro di ogni frame
    f1 = [fm.get_value_at_time(1, tt) for tt in t]
    f2 = [fm.get_value_at_time(2, tt) for tt in t]
    return np.stack([f0, f1, f2], axis=1).astype(np.float32), V


def formant_stats(F, V):
    """Media/std del log-formante (per formante) sui frame voiced del solo train."""
    mean, std = [], []
    for i in range(3):
        v = np.log(F[..., i][V & np.isfinite(F[..., i])])
        mean.append(v.mean()); std.append(v.std())
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)