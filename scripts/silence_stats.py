"""Gap 2, passo 1: percentuali di frame voiced, unvoiced e silenzio, separate per real e fake.
Silenzio = frame con energia RMS sotto (RMS massima del file - soglia dB) e senza F0 valido.
Riusa le etichette V già estratte (stesso ordine del manifest train_dev)."""
import argparse
import os
from multiprocessing import Pool
import numpy as np
import pandas as pd
import librosa
from sfatnet.utils import load_config
from sfatnet.data.preprocessing import load_fixed
from sfatnet.metrics import eer_auc

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/baseline.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--labels", default="data/processed/train_dev")
ap.add_argument("--n", type=int, default=4000)            # file totali, metà real e metà fake
ap.add_argument("--thr", type=float, nargs="+", default=[30, 40])
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--out", default="results/gap2_silence_stats.csv")
a = ap.parse_args()
cfg = load_config(a.config)


def rms_db(path):
    """Energia RMS in dB per frame, sugli stessi frame della STFT (512/256, center=False)."""
    x = load_fixed(path, cfg)
    r = librosa.feature.rms(y=x, frame_length=cfg.n_fft, hop_length=cfg.hop, center=False)[0]
    assert len(r) == cfg.L
    return 20 * np.log10(np.maximum(r, 1e-10))


if __name__ == "__main__":
    df = pd.read_csv(a.manifest)
    y_all = df["label"].to_numpy()
    rng = np.random.default_rng(cfg.seed)
    # campione bilanciato: real è la classe minoritaria, serve un numero sufficiente di file
    idx = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(y_all == c), min(a.n // 2, (y_all == c).sum()), replace=False)
        for c in (0, 1)]))
    y = y_all[idx]
    V = np.asarray(np.load(a.labels + "_V.npy", mmap_mode="r")[idx])     # (N, L) bool

    with Pool(a.workers) as pool:
        E = np.stack(pool.map(rms_db, df["path"].iloc[idx].tolist(), chunksize=32))

    rows = []
    for thr in a.thr:
        low = E < E.max(axis=1, keepdims=True) - thr     # bassa energia, relativa al file
        S = low & ~V                                     # voiced ha la precedenza (pYIN)
        U = ~V & ~S
        fv, fu, fs = V.mean(1), U.mean(1), S.mean(1)     # frazioni per file
        eer, auc, _ = eer_auc(y, fs)                     # silenzio usato da solo come score di fake
        for g, m in [("real", y == 0), ("fake", y == 1), ("all", np.ones_like(y, bool))]:
            rows.append(dict(
                threshold_db=thr, group=g, n_files=int(m.sum()),
                voiced_pct=100 * fv[m].mean(),
                unvoiced_pct=100 * fu[m].mean(),
                silence_pct=100 * fs[m].mean(),
                silence_pct_median=100 * np.median(fs[m]),
                silence_pct_std=100 * fs[m].std(),
                files_with_silence_pct=100 * (fs[m] > 0).mean(),
                voiced_low_energy_pct=100 * (low & V)[m].mean(),   # conflitti risolti a favore di voiced
                silence_only_auc=auc if g == "all" else np.nan,
                silence_only_eer=eer if g == "all" else np.nan))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))
