import torch
from sfatnet.utils import load_config
from sfatnet.models.sfatnet4 import SFATNet4


def test_model():
    cfg = load_config("configs/baseline.yaml")
    # interruttori dei gap: i default devono riprodurre il paper
    assert cfg.augment.enabled is False
    assert cfg.voicing.num_classes == 2

    m = SFATNet4(cfg)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"parametri: {n:.2f} M (paper: 41.8 M)")
    assert abs(n - 41.8) < 0.1
    out = m(torch.randn(2, cfg.n_samples))
    assert out["y_logit"].shape == (2,)
    assert out["F"].shape == (2, cfg.L, 3)
    assert out["v_logit"].shape == (2, cfg.L)
    assert torch.allclose(out["w"].sum(-1), torch.ones(2), atol=1e-5)


if __name__ == "__main__":
    test_model()
