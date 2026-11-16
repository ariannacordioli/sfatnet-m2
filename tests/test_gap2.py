"""Test del gap 2 (3 classi: 0 unvoiced, 1 voiced, 2 silenzio), senza dati reali."""
import math
import os
import numpy as np
import pytest
import torch
import torch.nn.functional as Fn
from sfatnet.utils import load_config
from sfatnet.overrides import apply_overrides
from sfatnet.models.sfatnet4 import SFATNet4
from sfatnet.models.decoders import refine_formants
from sfatnet.losses import sfatnet_loss
from sfatnet.data.labels import formant_stats, silence_mask
from sfatnet.explain import voiced_unvoiced_reliance, reliance_vus
from sfatnet.gap2 import load_partial, extract_vus, voicing_confusion, confusion_metrics

B, L = 2, 128
W = [1.0, 0.3, 0.3]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@pytest.fixture(scope="module")
def cfg3():
    return load_config("configs/gap2_vus.yaml")


@pytest.fixture(scope="module")
def m3(cfg3):
    torch.manual_seed(0)
    return SFATNet4(cfg3)


def fake_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    F = torch.rand(B, L, 3, generator=g) * 500 + 100                 # finito ovunque, > 0
    return F, torch.tensor([0, 1]), g


# 1. forme e parametri
def test_model_3_classi(cfg3, m3):
    out = m3(torch.randn(B, cfg3.n_samples))
    assert out["v_logit"].shape == (B, L, 3)
    assert out["y_logit"].shape == (B,)
    assert out["F"].shape == (B, L, 3)
    assert torch.allclose(out["w"].sum(-1), torch.ones(B), atol=1e-5)
    assert n_params(m3) == 41_800_199


def test_controllo_2_classi():
    cfg2 = apply_overrides(load_config("configs/gap2_vus.yaml"), ["voicing.num_classes=2"])
    m2 = SFATNet4(cfg2)
    assert n_params(m2) == 41_799_173
    assert m2(torch.randn(B, cfg2.n_samples))["v_logit"].shape == (B, L)


# 2. loss a 3 classi
def test_loss_3_classi_backward(cfg3, m3):
    F, y, g = fake_batch()
    V3 = torch.randint(0, 3, (B, L), generator=g).to(torch.int8)
    out = m3(torch.randn(B, cfg3.n_samples))
    loss, _ = sfatnet_loss(out, y, F, V3, torch.zeros(3), torch.ones(3), W)
    assert torch.isfinite(loss)
    loss.backward()
    m3.zero_grad(set_to_none=True)


def test_loss_3_classi_ce_ln3():
    F, y, g = fake_batch()
    V3 = torch.randint(0, 3, (B, L), generator=g).to(torch.int8)
    out = {"y_logit": torch.zeros(B), "v_logit": torch.zeros(B, L, 3), "F": F}
    _, parts = sfatnet_loss(out, y, F, V3, torch.zeros(3), torch.ones(3), W)
    assert parts["V"] == pytest.approx(math.log(3), abs=1e-6)


# 3. 2 classi: identica alla formula originale della baseline
def test_loss_2_classi_formula_baseline():
    F_gt, y, g = fake_batch()
    F_gt[0, :10, 1] = float("nan")                                    # alcuni F1 non definiti
    V = torch.rand(B, L, generator=g) > 0.5
    out = {"y_logit": torch.randn(B, generator=g), "v_logit": torch.randn(B, L, generator=g),
           "F": torch.rand(B, L, 3, generator=g) * 500 + 100}
    mean, std = torch.tensor([5.0, 6.0, 7.0]), torch.tensor([0.3, 0.4, 0.5])
    total, _ = sfatnet_loss(out, y, F_gt, V, mean, std, W)

    l_p = Fn.binary_cross_entropy_with_logits(out["y_logit"], y.float())
    l_v = Fn.binary_cross_entropy_with_logits(out["v_logit"], V.float())
    valid = V.unsqueeze(-1) & torch.isfinite(F_gt)
    d = (torch.log(out["F"]) - mean) / std - (torch.log(F_gt) - mean) / std
    ref = l_p + 0.3 * l_v + 0.3 * (d[valid] ** 2).mean()
    assert torch.allclose(total, ref, atol=1e-6)


# 4. i frame di silenzio non entrano nella MSE
def test_mse_esclude_silenzio():
    F_gt, y, g = fake_batch()
    V_sil = torch.randint(0, 2, (B, L), generator=g).to(torch.int8)
    V_sil[:, 40:80] = 2
    V_unv = V_sil.clone()
    V_unv[:, 40:80] = 0
    out = {"y_logit": torch.zeros(B), "v_logit": torch.randn(B, L, 3, generator=g),
           "F": torch.rand(B, L, 3, generator=g) * 500 + 100}
    _, p_sil = sfatnet_loss(out, y, F_gt, V_sil, torch.zeros(3), torch.ones(3), W)
    _, p_unv = sfatnet_loss(out, y, F_gt, V_unv, torch.zeros(3), torch.ones(3), W)
    assert p_sil["F"] == p_unv["F"]


# 5. formant_stats: V bool e V3 con (V3 == 1) == V
def test_formant_stats_bool_vs_int8():
    rng = np.random.default_rng(0)
    F = rng.uniform(60, 2700, (50, L, 3)).astype(np.float32)
    F[rng.random(F.shape) < 0.1] = np.nan
    V = rng.random((50, L)) > 0.5
    V3 = np.where(V, 1, rng.choice([0, 2], V.shape)).astype(np.int8)
    assert ((V3 == 1) == V).all()
    m_b, s_b = formant_stats(F, V)
    m_3, s_3 = formant_stats(F, V3)
    assert torch.equal(m_b, m_3) and torch.equal(s_b, s_3)


# 6. silence_mask: pausa = silenzio, tono no; il voiced ha la precedenza
def test_silence_mask_tono_con_pausa(cfg3):
    t = np.arange(cfg3.n_samples) / cfg3.sr
    x = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    a, b = 12000, 20000
    x[a:b] = 0
    start = np.arange(L) * cfg3.hop
    pausa = (start >= a) & (start + cfg3.n_fft <= b)                  # frame interamente nella pausa
    tono = (start + cfg3.n_fft <= a) | (start >= b)                   # frame interamente nel tono
    assert pausa.sum() > 0 and tono.sum() > 0

    s = silence_mask(x, np.zeros(L, bool), cfg3)
    assert s.shape == (L,)
    assert s[pausa].all() and not s[tono].any()

    s_v = silence_mask(x, pausa, cfg3)                                # V True sulla pausa
    assert not s_v[pausa].any()


# 7. caricamento --init (load_partial, usata da scripts/train_gap2.py)
def test_init_da_2_classi(cfg3, m3):
    cfg2 = apply_overrides(load_config("configs/gap2_vus.yaml"), ["voicing.num_classes=2"])
    sd = SFATNet4(cfg2).state_dict()
    skip = load_partial(m3, sd)
    assert sorted(skip) == ["V_dec.lin.bias", "V_dec.lin.weight"]
    new = m3.state_dict()
    for n, t in sd.items():
        if n not in skip:
            assert torch.equal(new[n], t), n


# 8. refine_formants
def test_refine_formants():
    g = torch.Generator().manual_seed(0)
    F = torch.rand(B, L, 3, generator=g) * 500 + 100
    v3 = torch.randn(B, L, 3, generator=g)
    r3 = refine_formants(F, v3)
    voiced = v3.argmax(-1) == 1
    assert (r3[~voiced] == 0).all() and torch.equal(r3[voiced], F[voiced])

    v2 = torch.randn(B, L, generator=g)
    assert torch.equal(refine_formants(F, v2), F * (torch.sigmoid(v2) >= 0.5).unsqueeze(-1))


# 9. analisi di reliance con un modello a 3 classi
def test_reliance_3_classi(cfg3, m3):
    torch.manual_seed(1)
    wav = torch.randn(8, cfg3.n_samples)
    wav = wav / wav.abs().amax(-1, keepdim=True)
    m3.eval()
    with torch.no_grad():
        p = torch.sigmoid(m3(wav)["y_logit"])
    thr = p.median().item()
    y = (p >= thr).long()                     # etichette = predizioni: entrambe le classi classificate bene
    assert 0 < y.sum() < len(y)
    loader = [{"wav": wav[i:i + 4], "y": y[i:i + 4]} for i in (0, 4)]

    res = voiced_unvoiced_reliance(m3, loader, thr, "cpu")
    for c in ("real", "fake"):
        r = res[c]
        assert set(r) == {"voiced_%", "unvoiced_%", "silence_%"}
        assert all(0 <= v <= 100 + 1e-4 for v in r.values())
        assert sum(r.values()) == pytest.approx(100, abs=1e-4)

    rows, eer, auc, _ = reliance_vus(m3, loader, "cpu", cfg3, cfg3.voicing.silence_db)
    assert len(rows) == 2
    for r in rows:
        assert r["attn_voiced_%"] + r["attn_unvoiced_%"] + r["attn_silence_%"] == pytest.approx(100, abs=1e-3)
        assert r["frames_voiced_%"] + r["frames_unvoiced_%"] + r["frames_silence_%"] == pytest.approx(100, abs=1e-3)


# 10. extract_silence: due wav sintetici, V finta, blocchi riprendibili
def test_extract_vus(cfg3, tmp_path):
    import soundfile as sf
    t = np.arange(cfg3.n_samples) / cfg3.sr
    tono = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    con_pausa = tono.copy()
    con_pausa[12000:20000] = 0
    paths = []
    for i, x in enumerate((tono, con_pausa)):
        p = tmp_path / f"f{i}.wav"
        sf.write(p, x, cfg3.sr)
        paths.append(str(p))
    rng = np.random.default_rng(0)
    V = rng.random((2, L)) > 0.5                                      # V bool finta
    out = str(tmp_path / "train_dev_vus")

    V3 = extract_vus(paths, V, cfg3, out, workers=1, block=1)       # 2 blocchi
    assert V3.shape == (2, L) and V3.dtype == np.int8
    assert set(np.unique(V3)) <= {0, 1, 2}
    assert ((V3 == 1) == V).all()
    assert (V3 == 2).any()                                            # la pausa produce silenzio
    assert sorted(os.listdir(out + "_blocks")) == ["00000_V.npy", "00001_V.npy"]

    # ripresa: blocchi completi saltati, stesso risultato
    assert np.array_equal(extract_vus(paths, V, cfg3, out, workers=1, block=1), V3)


# 11. matrice di confusione del voicing: modello casuale a 3 classi, batch finto
def test_voicing_confusion(cfg3, m3):
    g = torch.Generator().manual_seed(0)
    wav = torch.randn(3, cfg3.n_samples, generator=g)
    y = torch.tensor([0, 1, 1])
    V3 = torch.randint(0, 3, (3, L), generator=g).to(torch.int8)
    cm = voicing_confusion(m3, [{"wav": wav, "y": y, "V": V3}], "cpu", 3)
    assert cm["real"].shape == cm["fake"].shape == (3, 3)
    assert cm["real"].sum() == L and cm["fake"].sum() == 2 * L
    assert (cm["real"].sum(1) == np.bincount(V3[0].numpy(), minlength=3)).all()   # righe = vero V
    prec, rec, f1, acc = confusion_metrics(cm["real"] + cm["fake"])
    assert 0 <= acc <= 100
