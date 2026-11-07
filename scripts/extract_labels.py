import argparse
import os
from multiprocessing import Pool
import numpy as np
import pandas as pd
from tqdm import tqdm
from sfatnet.utils import load_config
from sfatnet.data.preprocessing import load_fixed
from sfatnet.data.labels import extract_labels

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/baseline.yaml")
ap.add_argument("--manifest", default="data/manifests/train_dev.csv")
ap.add_argument("--out", default="data/processed/train_dev")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--block", type=int, default=10000)
a = ap.parse_args()
cfg = load_config(a.config)


def work(path):
    return extract_labels(load_fixed(path, cfg), cfg)


def save(path, arr):
    np.save(path + ".tmp.npy", arr)           # scrittura atomica: file mai a metà
    os.replace(path + ".tmp.npy", path)


if __name__ == "__main__":
    paths = pd.read_csv(a.manifest)["path"].tolist()
    bdir = a.out + "_blocks"
    os.makedirs(bdir, exist_ok=True)
    starts = list(range(0, len(paths), a.block))

    with Pool(a.workers) as pool:
        for k, s in enumerate(tqdm(starts, desc="blocchi")):
            fF, fV = f"{bdir}/{k:05d}_F.npy", f"{bdir}/{k:05d}_V.npy"
            if os.path.exists(fV):             # V è l'ultimo file salvato: blocco completo
                continue
            res = pool.map(work, paths[s:s + a.block], chunksize=64)
            save(fF, np.stack([r[0] for r in res]))
            save(fV, np.stack([r[1] for r in res]))

    F = np.concatenate([np.load(f"{bdir}/{k:05d}_F.npy") for k in range(len(starts))])
    V = np.concatenate([np.load(f"{bdir}/{k:05d}_V.npy") for k in range(len(starts))])
    assert len(F) == len(V) == len(paths)
    np.save(a.out + "_F.npy", F)
    np.save(a.out + "_V.npy", V)
    print("etichette salvate:", F.shape, V.shape)
