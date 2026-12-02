import argparse
import os
from multiprocessing import Pool
import numpy as np
import pandas as pd
from tqdm import tqdm
from sfatnet.utils import load_config
from sfatnet.overrides import apply_overrides
from sfatnet.data.preprocessing import load_fixed
from sfatnet.data.addc import ADDC

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/gap1_robustness.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--family", choices=["addc", "asv5"], required=True)
ap.add_argument("--out", required=True, help="es. /mnt/cache/addc_train_dev.npy (int16, N x 33024: circa 21 GB per 323k file)")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--block", type=int, default=5000)
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()

cfg = apply_overrides(load_config(a.config), a.set)
paths = pd.read_csv(a.manifest)["path"].tolist()
N = len(paths)
mod = ADDC(getattr(cfg.augment, a.family), N, cfg.seed, cfg.sr, use_cache=False)
print("codec attivi:", mod.names, "| dimensione sottoinsiemi:", np.bincount(mod.ids).tolist(), flush=True)


def work(j):
    """Segnale preprocessato (come la baseline) -> codec del suo sottoinsieme -> allineato al pulito -> int16."""
    y = mod.codec_only(load_fixed(paths[j], cfg), j, np.random.default_rng([cfg.seed, j]))
    return np.round(np.clip(y, -1, 1) * 32767).astype(np.int16)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done_f = a.out + ".done"                       # blocchi completati: ripresa dopo un'interruzione
    start = int(open(done_f).read()) if os.path.exists(done_f) and os.path.exists(a.out) else 0
    mm = np.lib.format.open_memmap(a.out, mode="r+" if start else "w+", dtype=np.int16, shape=(N, cfg.n_samples))
    with Pool(a.workers) as pool:
        for s in tqdm(range(start, N, a.block), desc="blocchi"):
            idx = range(s, min(s + a.block, N))
            mm[s:s + len(idx)] = np.stack(pool.map(work, idx, chunksize=32))
            mm.flush()
            open(done_f, "w").write(str(s + len(idx)))
    print("cache scritta:", a.out, mm.shape)