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
from sfatnet.gap2 import (load_partial, extract_vus, voicing_confusion, confusion_metrics, true_runs,
                          silence_segments, remove_segments, random_block_mask, paired_bootstrap_delta)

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


# fase 2: rimozione del silenzio in valutazione
A_SIL, B_SIL = 47 * 256, 79 * 256                                     # tratto a -60 dB, allineato agli hop


def tono_con_pausa(cfg):
    t = np.arange(cfg.n_samples) / cfg.sr
    x = np.sin(2 * np.pi * 200 * t).astype(np.float32)
    x[A_SIL:B_SIL] *= 1e-3                                            # -60 dB rispetto al tono
    return x


def test_silence_segments(cfg3):
    x = tono_con_pausa(cfg3)
    s = silence_segments(x, cfg3)
    start = np.arange(L) * cfg3.hop
    pausa = (start >= A_SIL) & (start + cfg3.n_fft <= B_SIL)          # frame interamente nella pausa
    assert s.shape == (L,) and s.dtype == bool
    assert (s == pausa).all()                                         # pausa marcata, tono no


def test_remove_segments(cfg3):
    x = tono_con_pausa(cfg3)
    drop = silence_segments(x, cfg3)
    out = remove_segments(x, drop, cfg3)
    assert out.shape == (cfg3.n_samples,) and out.dtype == np.float32
    assert np.abs(out).max() == pytest.approx(1.0, abs=1e-6)

    # la parte non ripetuta è esattamente la concatenazione dei segmenti tenuti: nessun campione rimosso è presente
    seg = np.minimum(np.arange(cfg3.n_samples) // cfg3.hop, L - 1)
    kept = x[~drop[seg]]
    k = len(kept)
    assert k == cfg3.n_samples - drop.sum() * cfg3.hop
    j = (A_SIL // cfg3.hop) * cfg3.hop                               # giunzione nella parte tenuta
    far = np.ones(k, bool)
    far[j - 32:j + 32] = False
    assert np.allclose(out[:k][far], kept[far] / np.abs(kept).max(), atol=1e-6)
    assert np.all(np.abs(out[j - 32:j + 32]) <= np.abs(kept[j - 32:j + 32]) / np.abs(kept).max() + 1e-6)
    # resta solo l'ultimo hop della pausa: il frame 512 che lo contiene include già il tono
    assert (~drop[seg][A_SIL:B_SIL]).sum() == cfg3.hop
    assert np.array_equal(out[k:2 * k][:cfg3.n_samples - k], out[:cfg3.n_samples - k])   # pad per ripetizione

    assert remove_segments(x, np.zeros(L, bool), cfg3) is x           # maschera vuota: invariata


def test_random_block_mask():
    sil = np.zeros(L, bool)
    for s, e in ((10, 15), (40, 48), (90, 93), (120, 121)):
        sil[s:e] = True
    lens = sorted(e - s for s, e in true_runs(sil))
    m, n_split, exhausted = random_block_mask(sil, np.random.default_rng(0))
    assert m.sum() == sil.sum() and not (m & sil).any()
    assert sorted(e - s for s, e in true_runs(m)) == lens and n_split == 0 and not exhausted
    m2, _, _ = random_block_mask(sil, np.random.default_rng(0))
    assert np.array_equal(m, m2)                                      # deterministica a parità di seed
    assert any(not np.array_equal(m, random_block_mask(sil, np.random.default_rng(s))[0]) for s in range(1, 5))


def test_random_block_mask_spezzato_ed_esaurito():
    # run di silenzio di 6, poi [5 liberi, 1 silenzio] x 20: nessun tratto libero da 6
    sil = np.zeros(L, bool)
    sil[0:6] = True
    sil[11:126:6] = True
    assert max(e - s for s, e in true_runs(~sil)) == 5
    m, n_split, exhausted = random_block_mask(sil, np.random.default_rng(0))
    assert m.sum() == sil.sum() and not (m & sil).any()
    assert n_split == 1 and not exhausted

    # silenzio più dei segmenti liberi: tutti i liberi rimossi, segnalato
    sil = np.ones(L, bool)
    sil[50:60] = False
    m, _, exhausted = random_block_mask(sil, np.random.default_rng(0))
    assert exhausted and np.array_equal(m, ~sil)

    # nessun silenzio: maschera vuota
    m, n_split, exhausted = random_block_mask(np.zeros(L, bool), np.random.default_rng(0))
    assert not m.any() and n_split == 0 and not exhausted


def test_paired_bootstrap_delta():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = rng.random(300) + 0.5 * y
    assert paired_bootstrap_delta(y, s, s, n_boot=50) == (0.0, 0.0)  # stessi score: delta nullo
    lo, hi = paired_bootstrap_delta(y, s, rng.random(300), n_boot=50)  # score casuali: EER peggiore
    assert 0 < lo <= hi


# fase 3: fuori dominio (In-the-Wild)
def load_script(name):
    """Importa scripts/<name>.py (con la guardia __main__) come modulo."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_wavs(cfg, folder, n):
    """n wav sintetici a 16 kHz (toni con rumore, durate diverse, una pausa): lista dei percorsi."""
    import soundfile as sf
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        t = np.arange(int(cfg.sr * (1.0 + 0.4 * i))) / cfg.sr
        x = 0.5 * np.sin(2 * np.pi * (120 + 40 * i) * t) + 0.05 * rng.standard_normal(len(t))
        x[len(x) // 3:len(x) // 2] *= 1e-3                           # pausa: frame di silenzio
        p = os.path.join(folder, f"{i}.wav")
        sf.write(p, x.astype(np.float32), cfg.sr)
        paths.append(p)
    return paths


def test_itw_manifest(tmp_path):
    import pandas as pd
    mk = load_script("make_ood_manifest")
    for f in ("0.wav", "1.wav", "2.wav"):
        (tmp_path / f).write_bytes(b"")
    meta = pd.DataFrame({"file": ["0.wav", "1.wav", "2.wav"], "speaker": ["a", "b", "a"],
                         "label": ["bona-fide", "spoof", "bona-fide"]})
    meta.to_csv(tmp_path / "meta.csv", index=False)
    out = tmp_path / "m" / "itw.csv"
    mk.main(["--dataset", "itw", "--root", str(tmp_path), "--out", str(out)])
    df = pd.read_csv(out)
    assert list(df.columns) == ["path", "label"]
    assert df["label"].tolist() == [0, 1, 0]
    assert all(os.path.isabs(p) and os.path.isfile(p) for p in df["path"])

    # label inattese: errore che le mostra
    meta.assign(label=["bona-fide", "fake", "bonafide"]).to_csv(tmp_path / "meta.csv", index=False)
    with pytest.raises(ValueError, match="label inattese.*'fake'.*'bonafide'"):
        mk.itw(str(tmp_path))
    with pytest.raises(SystemExit, match="label inattese"):
        mk.main(["--dataset", "itw", "--root", str(tmp_path), "--out", str(out)])
    # colonne inattese
    meta.rename(columns={"label": "class"}).to_csv(tmp_path / "meta.csv", index=False)
    with pytest.raises(ValueError, match="colonne.*'class'"):
        mk.itw(str(tmp_path))
    # file mancante
    meta.to_csv(tmp_path / "meta.csv", index=False)
    os.remove(tmp_path / "2.wav")
    with pytest.raises(FileNotFoundError, match="1 file"):
        mk.itw(str(tmp_path))
    with pytest.raises(NotImplementedError):
        mk.timit_tts(str(tmp_path))


def test_for_manifest(tmp_path):
    import pandas as pd
    mk = load_script("make_ood_manifest")
    name = "file1.wav_16k.wav_norm.wav_mono.wav_silence.wav"           # stesso nome in real e fake, come in for-norm
    for cls in ("real", "fake"):
        (tmp_path / "testing" / cls).mkdir(parents=True)
        (tmp_path / "testing" / cls / name).write_bytes(b"")
    (tmp_path / "testing" / "fake" / "file2.wav").write_bytes(b"")
    (tmp_path / "testing" / "fake" / "note.txt").write_bytes(b"")     # ignorato
    out = tmp_path / "m" / "for.csv"
    mk.main(["--dataset", "for", "--root", str(tmp_path), "--out", str(out)])
    df = pd.read_csv(out)
    assert list(df.columns) == ["path", "label"]
    assert sorted(df["label"].tolist()) == [0, 1, 1]
    assert all(os.path.isabs(p) and os.path.isfile(p) for p in df["path"])
    assert all(("real" in p) == (l == 0) for p, l in zip(df["path"], df["label"]))
    # cartella mancante o senza .wav
    for f in (tmp_path / "testing" / "real").iterdir():
        f.unlink()
    with pytest.raises(FileNotFoundError, match="nessun file"):
        mk.fake_or_real(str(tmp_path))
    (tmp_path / "testing" / "real").rmdir()
    with pytest.raises(FileNotFoundError, match="cartella mancante"):
        mk.fake_or_real(str(tmp_path))
    with pytest.raises(SystemExit, match="cartella mancante"):
        mk.main(["--dataset", "for", "--root", str(tmp_path), "--out", str(out)])


@pytest.mark.parametrize("config", ["configs/baseline.yaml", "configs/gap2_vus.yaml"])
def test_dump_ood(config, tmp_path):
    import re
    import subprocess
    import sys
    import pandas as pd
    from torch.utils.data import DataLoader
    from sfatnet.data.dataset import SpoofDataset
    from sfatnet.data.preprocessing import load_fixed
    from sfatnet.metrics import eer_auc
    cfg = load_config(config)
    db = load_config("configs/gap2_vus.yaml").voicing.silence_db
    torch.manual_seed(0)
    model = SFATNet4(cfg).eval()                                      # pesi casuali
    ckpt = tmp_path / "w.pt"
    torch.save(model.state_dict(), ckpt)
    paths = write_wavs(cfg, tmp_path, 6)
    manifest = tmp_path / "ood.csv"                                   # senza colonna condition
    pd.DataFrame({"path": paths, "label": [0, 1, 0, 1, 0, 1]}).to_csv(manifest, index=False)

    r = subprocess.run([sys.executable, "scripts/dump_ood.py", "--config", config, "--ckpt", str(ckpt),
                        "--manifest", str(manifest), "--name", "t", "--n", "0", "--workers", "0",
                        "--out-dir", str(tmp_path / "ood")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = np.load(tmp_path / "ood" / "t.npz")
    N = len(paths)
    assert set(d.files) == {"path", "label", "score", "w", "v_hat", "sil"}
    assert d["path"].tolist() == paths and d["label"].tolist() == [0, 1, 0, 1, 0, 1]
    assert d["score"].shape == (N,) and d["score"].dtype == np.float32
    assert d["w"].shape == (N, L) and d["w"].dtype == np.float16
    assert d["v_hat"].shape == (N, L) and d["v_hat"].dtype == np.int8
    assert d["sil"].shape == (N, L) and d["sil"].dtype == bool
    assert np.allclose(d["w"].astype(np.float32).sum(1), 1, atol=1e-2)
    assert set(np.unique(d["v_hat"])) <= set(range(cfg.voicing.num_classes))
    assert d["sil"].any()                                             # la pausa produce silenzio
    for i, p in enumerate(paths):                                     # regola delle etichette sulla finestra
        assert np.array_equal(d["sil"][i], silence_segments(load_fixed(p, cfg), cfg, db))

    # EER stampato = EER ricalcolato dal .npz = EER di reliance_vus (analyze_vus.py) sullo stesso set
    eer, auc, _ = eer_auc(d["label"], d["score"])
    m = re.search(r"EER ([\d.]+) \| AUC ([\d.]+)", r.stdout)
    assert float(m.group(1)) == pytest.approx(eer, abs=1e-3) and float(m.group(2)) == pytest.approx(auc, abs=1e-3)
    dl = DataLoader(SpoofDataset(str(manifest), np.arange(N), cfg), cfg.micro_batch, num_workers=0)
    _, eer_r, auc_r, _ = reliance_vus(model, dl, "cpu", cfg, db)
    assert eer == pytest.approx(eer_r, abs=1e-6) and auc == pytest.approx(auc_r, abs=1e-6)
