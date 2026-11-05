import torch


@torch.no_grad()
def voiced_unvoiced_reliance(model, loader, thr, dev):
    """Campioni classificati correttamente (soglia = EER): frazione di attenzione
    su frame voiced vs unvoiced, separata per real e fake (Fig. 3)."""
    model.eval()
    share = {0: [], 1: []}
    for b in loader:
        out = model(b["wav"].to(dev))
        pred = (torch.sigmoid(out["y_logit"]) >= thr).long().cpu()
        voiced = (torch.sigmoid(out["v_logit"]) >= 0.5).float()
        s = (out["w"] * voiced).sum(-1).cpu()                  # i pesi sommano a 1
        ok = pred == b["y"]
        for c in (0, 1):
            share[c].append(s[ok & (b["y"] == c)])
    res = {}
    for c, name in ((0, "real"), (1, "fake")):
        v = 100 * torch.cat(share[c]).mean().item()
        res[name] = {"voiced_%": v, "unvoiced_%": 100 - v}
    return res