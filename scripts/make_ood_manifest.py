"""Gap 2, fase 3: manifest path,label dei dataset fuori dominio, come data/manifests/train_dev.csv.
Percorsi assoluti; 0 = real (bonafide), 1 = fake (spoof). Una funzione per dataset.
    python scripts/make_ood_manifest.py --dataset itw
    python scripts/make_ood_manifest.py --dataset for
"""
import argparse
import os
import pandas as pd

ITW_COLUMNS = ["file", "speaker", "label"]
ITW_LABELS = {"bona-fide": 0, "spoof": 1}


def itw(root):
    """In-the-Wild (release_in_the_wild): meta.csv con colonne file,speaker,label;
    file relativo a root, label in {bona-fide, spoof}. Errore se colonne, label o file non tornano."""
    meta = pd.read_csv(os.path.join(root, "meta.csv"))
    if sorted(meta.columns) != sorted(ITW_COLUMNS):
        raise ValueError(f"colonne di meta.csv inattese: {list(meta.columns)} (attese {ITW_COLUMNS})")
    bad = meta.loc[~meta["label"].isin(list(ITW_LABELS)), "label"]
    if len(bad):
        raise ValueError(f"label inattese in meta.csv: {bad.value_counts(dropna=False).to_dict()} "
                         f"(attese {list(ITW_LABELS)})")
    df = pd.DataFrame({"path": [os.path.abspath(os.path.join(root, f)) for f in meta["file"]],
                       "label": meta["label"].map(ITW_LABELS).astype(int)})
    missing = df.loc[~df["path"].map(os.path.isfile), "path"]
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} file di meta.csv mancanti, es. {missing.head(5).tolist()}")
    return df


FOR_LABELS = {"real": 0, "fake": 1}
FOR_SPLIT = "testing"


def fake_or_real(root):
    """FakeOrReal, versione for-norm (16 kHz mono, bilanciata per genere e classe), solo lo split di test:
    root/testing/{real,fake}/*.wav (4.634 file: 2.264 real, 2.370 fake). I nomi dei file si ripetono
    tra real e fake (es. file1.wav_16k.wav_norm.wav_mono.wav_silence.wav): l'etichetta viene dalla cartella,
    il percorso resta assoluto. Errore se manca una cartella o se una cartella non ha .wav."""
    rows = []
    for cls, lab in FOR_LABELS.items():
        d = os.path.join(root, FOR_SPLIT, cls)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"cartella mancante: {d}")
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(".wav"))
        if not files:
            raise FileNotFoundError(f"nessun file .wav in {d}")
        rows += [(os.path.abspath(os.path.join(d, f)), lab) for f in files]
    return pd.DataFrame(rows, columns=["path", "label"])


def timit_tts(root):
    # TIMIT-TTS: da implementare quando i dati sono sulla VM (sottoinsiemi e real di riferimento da decidere)
    raise NotImplementedError("TIMIT-TTS: manifest non ancora implementato")


DATASETS = {"itw": itw, "for": fake_or_real, "timit-tts": timit_tts}
ROOTS = {"itw": "/mnt/itw/release_in_the_wild", "for": "/mnt/for/for-norm"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--root", default=None, help="default: itw /mnt/itw/release_in_the_wild, for /mnt/for/for-norm")
    ap.add_argument("--out", default=None, help="default: data/manifests/<dataset>.csv")
    a = ap.parse_args(argv)
    root = a.root or ROOTS.get(a.dataset)
    out = a.out or f"data/manifests/{a.dataset}.csv"
    try:
        df = DATASETS[a.dataset](root)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"errore: {e}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{a.dataset}: totale {len(df)} | real {(df.label == 0).sum()} | fake {(df.label == 1).sum()} -> {out}")
    return df


if __name__ == "__main__":
    main()
