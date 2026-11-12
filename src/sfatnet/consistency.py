import torch
import torch.nn.functional as Fn


class FeatureTap:
    """Cattura z (l'ingresso di model.P) con un hook: SFATNet4 non viene modificato."""
    def __init__(self, model):
        self.z = None
        model.P.register_forward_hook(lambda m, inp, out: setattr(self, "z", inp[0]))


def ramp(ep, start, end):
    return float(min(1.0, max(0.0, (ep - start) / max(1, end - start))))


def consistency_loss(oc, od, zc, zd, c):
    """Teacher = pulito (detach), student = degradato. Tre livelli: feature, decisione, attenzione."""
    l_feat = (1 - Fn.cosine_similarity(zd.float(), zc.detach().float(), dim=-1)).mean()
    t = oc["y_logit"].detach()                                       # KL tra Bernoulli = CE - entropia (nulla se uguali)
    l_kd = (Fn.binary_cross_entropy_with_logits(od["y_logit"], torch.sigmoid(t))
            - Fn.binary_cross_entropy_with_logits(t, torch.sigmoid(t)))
    p, q = oc["w"].detach().clamp_min(1e-8), od["w"].clamp_min(1e-8)
    l_att = (p * (p.log() - q.log())).sum(-1).mean()                 # KL(w_pulito || w_degradato)
    return c.feat * l_feat + c.kd * l_kd + c.att * l_att