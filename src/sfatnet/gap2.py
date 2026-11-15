"""Gap 2: funzioni riusabili (caricamento parziale dei pesi, etichette a 3 classi)."""
import os
from functools import partial
from multiprocessing import Pool
import numpy as np
from sfatnet.data.preprocessing import load_fixed
from sfatnet.data.labels import silence_mask


def load_partial(model, state_dict):
    """Carica le chiavi con la stessa forma, salta quelle con forma diversa
    (con 3 classi: V_dec.lin). Ritorna le chiavi saltate (reinizializzate)."""
    own = model.state_dict()
    skip = [n for n, t in state_dict.items() if n in own and own[n].shape != t.shape]
    model.load_state_dict({n: t for n, t in state_dict.items() if n not in skip}, strict=False)
    return skip


def vus_from_file(item, cfg):
    """item = (path, riga di V bool) -> V3 (L,) int8: 0 unvoiced, 1 voiced, 2 silenzio."""
    path, v = item
    x = load_fixed(path, cfg)
    return np.where(silence_mask(x, v, cfg), 2, v).astype(np.int8)


def _save(path, arr):
    np.save(path + ".tmp.npy", arr)           # scrittura atomica: file mai a metà
    os.replace(path + ".tmp.npy", path)


def extract_vus(paths, V, cfg, out, workers=8, block=10000):
    """V3 per tutti i file, nell'ordine del manifest, a blocchi riprendibili in <out>_blocks
    (come scripts/extract_labels.py). Ritorna V3 (N, L) int8."""
    bdir = out + "_blocks"
    os.makedirs(bdir, exist_ok=True)
    starts = list(range(0, len(paths), block))
    work = partial(vus_from_file, cfg=cfg)
    with Pool(workers) as pool:
        for k, s in enumerate(starts):
            f = f"{bdir}/{k:05d}_V.npy"
            if os.path.exists(f):              # blocco già completo
                continue
            res = pool.map(work, zip(paths[s:s + block], V[s:s + block]), chunksize=64)
            _save(f, np.stack(res))
            print(f"blocco {k + 1}/{len(starts)}", flush=True)
    return np.concatenate([np.load(f"{bdir}/{k:05d}_V.npy") for k in range(len(starts))])
