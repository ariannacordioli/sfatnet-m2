import argparse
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
ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
cfg = load_config(a.config)


def work(path):
    return extract_labels(load_fixed(path, cfg), cfg)


if __name__ == "__main__":
    paths = pd.read_csv(a.manifest)["path"].tolist()
    with Pool(a.workers) as p:
        res = list(tqdm(p.imap(work, paths, chunksize=64), total=len(paths)))
    np.save(a.out + "_F.npy", np.stack([r[0] for r in res]))      # (N, L, 3)
    np.save(a.out + "_V.npy", np.stack([r[1] for r in res]))      # (N, L)