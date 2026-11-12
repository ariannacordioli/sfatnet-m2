import numpy as np
import torch
from sfatnet.utils import load_config
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.consistency import FeatureTap, consistency_loss
from sfatnet.data.augment import align
from sfatnet.data.addc import subset_ids
from sfatnet.data.rawboost import process_rawboost
from sfatnet.overrides import apply_overrides


def test_align():
    x = np.random.default_rng(0).standard_normal(33024).astype(np.float32)
    y = np.pad(x, (500, 0))                          # segnale ritardato di 500 campioni
    z, lag = align(x, y)
    assert lag == 500 and np.allclose(z, x)


def test_rawboost():
    a = load_config("configs/gap1_robustness.yaml").augment.rawboost
    x = np.random.default_rng(0).standard_normal(33024).astype(np.float32) * 0.1
    for algo in range(1, 9):                         # 1-8 come nel repo ufficiale
        y = process_rawboost(x.copy(), 16000, a, algo)
        assert y.shape == x.shape and np.isfinite(y).all()


def test_override():
    cfg = apply_overrides(load_config("configs/gap1_robustness.yaml"), ["augment.paired=false", "cons.att=0", "lr=3e-5"])
    assert cfg.augment.paired is False and cfg.cons.att == 0 and abs(cfg.lr - 3e-5) < 1e-12


def test_addc_sottoinsiemi():
    assert np.bincount(subset_ids(6000, 6, 0)).tolist() == [1000] * 6   # sei sottoinsiemi di uguale dimensione


def test_tap_e_consistenza():
    cfg = load_config("configs/gap1_robustness.yaml")
    m = SFATNet4(cfg); tap = FeatureTap(m)
    out = m(torch.randn(4, cfg.n_samples))
    assert tap.z.shape == (4, cfg.L, cfg.D)
    oc = {k: v[:2] for k, v in out.items()}
    assert consistency_loss(oc, oc, tap.z[:2], tap.z[:2], cfg.cons).abs() < 1e-5   # pulito == degradato
    od = {k: v[2:] for k, v in out.items()}
    assert consistency_loss(oc, od, tap.z[:2], tap.z[2:], cfg.cons) > 0


def test_default_baseline():
    assert load_config("configs/baseline.yaml").augment.enabled is False   # la baseline non cambia