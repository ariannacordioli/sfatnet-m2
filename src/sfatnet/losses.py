import torch
import torch.nn.functional as Fn


def sfatnet_loss(out, y, F_gt, V_gt, mean, std, w):
    """Ritorna (perdita totale, componenti per il log)."""
    l_p = Fn.binary_cross_entropy_with_logits(out["y_logit"], y.float())
    if out["v_logit"].ndim == 3:                                     # gap 2: CE su 0/1/2
        l_v = Fn.cross_entropy(out["v_logit"].transpose(1, 2), V_gt.long())
    else:                                                            # paper: BCE voiced/unvoiced
        l_v = Fn.binary_cross_entropy_with_logits(out["v_logit"], V_gt.float())
    valid = (V_gt == 1).unsqueeze(-1) & torch.isfinite(F_gt)         # solo frame voiced (bool o int8)
    pred = (torch.log(out["F"]) - mean) / std                        # log + standardizzazione
    tgt = (torch.log(F_gt) - mean) / std
    l_f = ((pred - tgt)[valid] ** 2).mean() if valid.any() else out["F"].sum() * 0
    total = w[0] * l_p + w[1] * l_v + w[2] * l_f
    return total, {"P": l_p.item(), "V": l_v.item(), "F": l_f.item()}
