"""Gap 2: funzioni riusabili (caricamento parziale dei pesi, etichette a 3 classi,
test di rimozione del silenzio)."""
import os
from functools import partial
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
from sfatnet.data.preprocessing import load_fixed, fit_window
from sfatnet.data.labels import silence_mask, rms_db, low_energy
from sfatnet.metrics import eer_auc
from sfatnet.models.sfatnet4 import SFATNet4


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


def voicing_confusion(model, loader, dev, num_classes):
    """Matrici di confusione per frame del voicing (righe = vero V, colonne = predetto),
    separate per real (y=0) e fake (y=1). Predizione: argmax con 3 classi, sigmoid >= 0.5 con 2.
    Ritorna {"real": (C, C), "fake": (C, C)} di conteggi int64 (numpy)."""
    C = num_classes
    cm = {c: torch.zeros(C * C, dtype=torch.long) for c in ("real", "fake")}
    model.eval()
    with torch.no_grad():
        for b in loader:
            v = model(b["wav"].to(dev))["v_logit"].float().cpu()
            pred = v.argmax(-1) if C == 3 else (torch.sigmoid(v) >= 0.5).long()
            true = b["V"].long()                    # bool (2 classi) o int8 (3 classi) -> 0..C-1
            for c, lab in (("real", 0), ("fake", 1)):
                m = b["y"] == lab
                cm[c] += torch.bincount((true[m] * C + pred[m]).flatten(), minlength=C * C)
    return {c: t.view(C, C).numpy() for c, t in cm.items()}


def confusion_metrics(cm):
    """Da una matrice (C, C) di conteggi: precisione, richiamo, F1 per classe (in %) e accuratezza (%)."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    div = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    prec, rec = div(tp, cm.sum(0)), div(tp, cm.sum(1))
    f1 = div(2 * prec * rec, prec + rec)
    acc = tp.sum() / cm.sum() if cm.sum() > 0 else np.nan
    return 100 * prec, 100 * rec, 100 * f1, 100 * acc


# --- fase 2: rimozione del silenzio in valutazione ---

def clean_subset(manifest, n, seed):
    """Sottoinsieme clean dell'eval usato dalle analisi post-hoc (analyze_vus.py, silence_removal.py):
    righe 'clean' del manifest, poi n file casuali (random_state = seed del config); n = 0 -> tutto.
    L'indice del DataFrame è la posizione nel manifest (per SpoofDataset)."""
    df = pd.read_csv(manifest)
    if "condition" in df:
        df = df[df["condition"] == "clean"]
    if n > 0:
        df = df.sample(min(n, len(df)), random_state=seed)
    return df


def load_model(cfg, ckpt, dev):
    """SFATNet4 con i pesi di ckpt (caricamento stretto), in modalità eval."""
    model = SFATNet4(cfg).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    return model.eval()


def true_runs(mask):
    """Tratti contigui True di una maschera 1D: lista di (inizio, fine) con fine esclusa."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def silence_segments(window, cfg, db=None):
    """Maschera (L,) bool dei frame di silenzio sulla finestra preprocessata (n_samples campioni).
    Stessa funzione delle etichette (labels.silence_mask: RMS 512/256, center=False,
    soglia = RMS max della finestra - db), senza l'esclusione dei frame voiced (V tutto False)."""
    return silence_mask(window, np.zeros(cfg.L, bool), cfg, db)


def remove_segments(window, drop_mask, cfg, fade_ms=2):
    """Rimuove i segmenti marcati. Segmento i = campioni [i*hop, (i+1)*hop); la coda dopo
    l'ultimo hop segue l'ultimo segmento. A ogni giunzione: fade-out e fade-in lineari di
    fade_ms (32 campioni a 16 kHz) sui due pezzi, senza sovrapporli. Poi picco a 1.0 e pad
    per ripetizione a n_samples (fit_window, come nella pipeline). Maschera vuota -> finestra invariata."""
    drop = np.asarray(drop_mask, bool)
    if not drop.any():
        return window
    keep = true_runs(~drop)
    assert keep, "nessun segmento tenuto"
    nf = int(round(fade_ms * cfg.sr / 1000))
    ramp = np.arange(1, nf + 1, dtype=np.float32) / (nf + 1)              # in (0, 1), crescente
    pieces = []
    for s, e in keep:
        end = len(window) if e == cfg.L else e * cfg.hop                  # coda con l'ultimo segmento
        pieces.append(window[s * cfg.hop:end].copy())
    for left, right in zip(pieces[:-1], pieces[1:]):                     # giunzioni interne
        left[-nf:] *= ramp[::-1]
        right[:nf] *= ramp
    return fit_window(np.concatenate(pieces), cfg)


def _free_starts(free, chosen, n):
    """Inizi s con free[s:s+n] tutto True. Si preferiscono quelli non adiacenti ai blocchi già
    scelti (così i blocchi non si fondono e restano le stesse lunghezze dei run)."""
    cs = np.concatenate([[0], np.cumsum(free)])
    s = np.flatnonzero(cs[n:] - cs[:-n] == n) if n <= len(free) else np.array([], int)
    pad = np.concatenate([[False], chosen, [False]])
    apart = s[~pad[s] & ~pad[s + n + 1]]                                   # chosen[s-1], chosen[s+n]
    return apart if len(apart) else s


def random_block_mask(silence, rng):
    """Maschera di controllo: tanti segmenti quanti il silenzio, a blocchi contigui con le stesse
    lunghezze dei run di silenzio (dal più lungo), in posizioni casuali fra i segmenti non di
    silenzio, senza sovrapposizioni. Un blocco senza spazio è spezzato sui tratti liberi più lunghi.
    Ritorna (maschera (L,) bool, n. di blocchi spezzati, esaurito): esaurito = i segmenti non di
    silenzio non bastano e sono stati rimossi tutti."""
    sil = np.asarray(silence, bool)
    chosen = np.zeros_like(sil)
    n_split = 0
    for n in sorted((e - s for s, e in true_runs(sil)), reverse=True):
        split = False
        while n > 0:
            free = ~sil & ~chosen
            if not free.any():
                break
            starts = _free_starts(free, chosen, n)
            if len(starts):
                s = rng.choice(starts)
                chosen[s:s + n] = True
                n = 0
            else:                                    # nessuno spazio: occupa il tratto libero più lungo
                s, e = max(true_runs(free), key=lambda r: r[1] - r[0])
                chosen[s:e] = True
                n -= e - s
                split = True
        n_split += split
    exhausted = bool(chosen.sum() < sil.sum())
    if exhausted:
        assert (chosen == ~sil).all()
    else:
        assert chosen.sum() == sil.sum()
    assert not (chosen & sil).any()
    return chosen, n_split, exhausted


def paired_bootstrap_delta(y, s_ref, s_new, n_boot=1000, seed=0):
    """IC 95% di EER(s_new) - EER(s_ref) con bootstrap appaiato sui file: gli stessi indici
    per i due score (e, a parità di seed e di n, per ogni chiamata). Ritorna (basso, alto) in punti %."""
    rng = np.random.default_rng(seed)
    d = np.full(n_boot, np.nan)
    for k in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():                 # servono entrambe le classi
            d[k] = eer_auc(y[i], s_new[i])[0] - eer_auc(y[i], s_ref[i])[0]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(lo), float(hi)


# --- fase 3: analisi fuori dominio (In-the-Wild; poi FoR e TIMIT-TTS) ---

@torch.no_grad()
def ood_outputs(model, loader, dev, cfg, db):
    """Uscite per file e per frame (scripts/dump_ood.py), nell'ordine del loader:
    score (N,) float32 = P(fake); w (N, L) float16 = attenzione del pooling (la stessa di reliance_vus);
    v_hat (N, L) int8 = voicing predetto (argmax con 3 classi, sigmoid >= 0.5 con 2);
    sil (N, L) bool = bassa energia sulla finestra preprocessata (regola delle etichette, soglia db),
    senza la precedenza del voiced: il silenzio di reliance_vus è sil & (v_hat != 1)."""
    model.eval()
    res = {k: [] for k in ("score", "w", "v_hat", "sil")}
    for b in loader:
        out = model(b["wav"].to(dev))
        v = out["v_logit"]
        v_hat = v.argmax(-1) if v.ndim == 3 else (torch.sigmoid(v) >= 0.5).long()
        res["score"].append(torch.sigmoid(out["y_logit"]).float().cpu().numpy())
        res["w"].append(out["w"].float().cpu().numpy().astype(np.float16))
        res["v_hat"].append(v_hat.cpu().numpy().astype(np.int8))
        res["sil"].append(low_energy(rms_db(b["wav"].numpy(), cfg), db))
    return {k: np.concatenate(v) for k, v in res.items()}
