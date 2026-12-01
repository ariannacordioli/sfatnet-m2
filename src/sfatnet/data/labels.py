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
    if cfg.voicing.num_classes == 3:                    # gap 2: 0 unvoiced, 1 voiced, 2 silenzio
        V = np.where(silence_mask(x, V, cfg), 2, V).astype(np.int8)
    return np.stack([f0, f1, f2], axis=1).astype(np.float32), V


# --- gap 2: silenzio (usato solo con voicing.num_classes: 3 e nell'analisi post-hoc) ---

def rms_db(x, cfg):
    """RMS in dB per frame (512/256, center=False, finestra rettangolare): (..., n_samples) -> (..., L)."""
    r = librosa.feature.rms(y=x, frame_length=cfg.n_fft, hop_length=cfg.hop, center=False)[..., 0, :]
    assert r.shape[-1] == cfg.L
    return 20 * np.log10(np.maximum(r, 1e-10))


def low_energy(e, db):
    """Frame con RMS sotto l'RMS massimo del file meno db (e: (..., L) in dB)."""
    return e < e.max(axis=-1, keepdims=True) - db


def silence_mask(x, V, cfg, db=None):
    """Silenzio = bassa energia e nessun F0 valido (il voiced ha la precedenza).
    db: default cfg.voicing.silence_db; 40 dB è un'ablazione."""
    db = cfg.voicing.silence_db if db is None else db
    return low_energy(rms_db(x, cfg), db) & ~np.asarray(V, bool)


def formant_stats(F, V):
    """Media/std del log-formante (per formante) sui frame voiced del solo train."""
    mean, std = [], []
    for i in range(3):
        v = np.log(F[..., i][(V == 1) & np.isfinite(F[..., i])])
        mean.append(v.mean()); std.append(v.std())
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)