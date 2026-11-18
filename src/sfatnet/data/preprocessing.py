import numpy as np
import librosa
import soundfile as sf
import torch


def load_fixed(path, cfg):
    """Audio -> mono 16 kHz, senza silenzio ai bordi, lunghezza fissa
    (pad per ripetizione / troncamento), picco normalizzato a 1.0."""
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != cfg.sr:
        x = librosa.resample(x, orig_sr=sr, target_sr=cfg.sr)
    xt, _ = librosa.effects.trim(x, top_db=cfg.trim_db)
    x = xt if len(xt) > 0 else x
    return fit_window(x, cfg)


def fit_window(x, cfg):
    """Lunghezza fissa (pad per ripetizione / troncamento dall'inizio), picco normalizzato a 1.0.
    Coda di load_fixed, separata per riusarla nel gap 2 (rimozione del silenzio)."""
    if len(x) < cfg.n_samples:
        x = np.tile(x, int(np.ceil(cfg.n_samples / len(x))))
    x = x[: cfg.n_samples]
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def stft_features(x, cfg):
    """Eq. (1): x (B, n_samples) -> log|X| e sin(angle X), ciascuno (B, L, M).
    Un token = un frame con tutti i bin di frequenza."""
    win = torch.hann_window(cfg.n_fft, device=x.device)
    S = torch.stft(x, cfg.n_fft, cfg.hop, cfg.n_fft, win,
                   center=False, return_complex=True)          # (B, 257, L)
    S = S[:, : cfg.M, :].transpose(1, 2)                        # (B, L, M)
    return torch.log(S.abs().clamp_min(1e-8)), torch.sin(S.angle())