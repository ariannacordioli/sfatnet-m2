import numpy as np
import torch
from sfatnet.data.labels import rms_db, low_energy
from sfatnet.metrics import eer_auc


@torch.no_grad()
def voiced_unvoiced_reliance(model, loader, thr, dev):
    """Campioni classificati correttamente (soglia = EER): frazione di attenzione
    su frame voiced vs unvoiced, separata per real e fake (Fig. 3).
    Con 3 classi (gap 2) classi per frame da argmax: voiced == 1, silenzio == 2,
    e si aggiunge "silence_%"."""
    model.eval()
    share, sil_share = {0: [], 1: []}, {0: [], 1: []}
    three = None
    for b in loader:
        out = model(b["wav"].to(dev))
        pred = (torch.sigmoid(out["y_logit"]) >= thr).long().cpu()
        three = out["v_logit"].ndim == 3
        if three:
            cls = out["v_logit"].argmax(-1)
            voiced, sil = (cls == 1).float(), (cls == 2).float()
        else:
            voiced = (torch.sigmoid(out["v_logit"]) >= 0.5).float()
        s = (out["w"] * voiced).sum(-1).cpu()                  # i pesi sommano a 1
        ok = pred == b["y"]
        for c in (0, 1):
            m = ok & (b["y"] == c)
            share[c].append(s[m])
            if three:
                sil_share[c].append((out["w"] * sil).sum(-1).cpu()[m])
    res = {}
    for c, name in ((0, "real"), (1, "fake")):
        v = 100 * torch.cat(share[c]).mean().item()
        if three:
            si = 100 * torch.cat(sil_share[c]).mean().item()
            res[name] = {"voiced_%": v, "unvoiced_%": 100 - v - si, "silence_%": si}
        else:
            res[name] = {"voiced_%": v, "unvoiced_%": 100 - v}
    return res


@torch.no_grad()
def reliance_vus(model, loader, dev, cfg, db):
    """Gap 2, analisi post-hoc di un modello a 2 classi: voiced da V̂ del modello,
    silenzio dall'energia del wav (stessa regola di labels.silence_mask, voiced con precedenza).
    Soglia = EER sul set analizzato; solo campioni classificati correttamente.
    Ritorna (righe per real/fake, EER %, AUC %, soglia)."""
    model.eval()
    ys, ps, attn, frac = [], [], [], []
    for b in loader:
        out = model(b["wav"].to(dev))
        if out["v_logit"].ndim == 3:                             # gap 2: voiced dall'argmax
            voiced = (out["v_logit"].argmax(-1) == 1).cpu().numpy()
        else:
            voiced = (torch.sigmoid(out["v_logit"]) >= 0.5).cpu().numpy()
        # silenzio sempre dalla regola dell'energia (non dalla classe 2 predetta), così
        # il confronto con la baseline a 2 classi usa la stessa definizione
        sil = low_energy(rms_db(b["wav"].numpy(), cfg), db) & ~voiced
        cls = np.where(sil, 2, voiced.astype(np.int8))           # 0 unvoiced, 1 voiced, 2 silenzio
        onehot = np.eye(3, dtype=np.float32)[cls]                # (B, L, 3)
        w = out["w"].float().cpu().numpy()
        attn.append(np.einsum("bl,blc->bc", w, onehot))          # quota di attenzione per classe
        frac.append(onehot.mean(1))                              # quota di frame per classe
        ps.append(torch.sigmoid(out["y_logit"]).float().cpu().numpy())
        ys.append(b["y"].numpy())
    y, p, attn, frac = map(np.concatenate, (ys, ps, attn, frac))
    eer, auc, thr = eer_auc(y, p)
    ok = (p >= thr).astype(int) == y
    rows = []
    for c, name in ((0, "real"), (1, "fake")):
        m = ok & (y == c)
        A, Fr = 100 * attn[m].mean(0), 100 * frac[m].mean(0)
        rows.append({"class": name, "n_correct": int(m.sum()),
                     "attn_voiced_%": A[1], "attn_unvoiced_%": A[0], "attn_silence_%": A[2],
                     "frames_voiced_%": Fr[1], "frames_unvoiced_%": Fr[0], "frames_silence_%": Fr[2]})
    return rows, eer, auc, thr