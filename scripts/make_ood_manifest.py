"""Gap 2, fase 3: manifest path,label dei dataset fuori dominio, come data/manifests/train_dev.csv.
Percorsi assoluti; 0 = real (bonafide), 1 = fake (spoof). Una funzione per dataset.
    python scripts/make_ood_manifest.py --dataset itw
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


def fake_or_real(root):
    # FoR (Fake-or-Real): da implementare quando i dati sono sulla VM (versione e struttura da decidere)
    raise NotImplementedError("FoR: manifest non ancora implementato")


def timit_tts(root):
    # TIMIT-TTS: da implementare quando i dati sono sulla VM (sottoinsiemi e real di riferimento da decidere)
    raise NotImplementedError("TIMIT-TTS: manifest non ancora implementato")


DATASETS = {"itw": itw, "for": fake_or_real, "timit-tts": timit_tts}
ROOTS = {"itw": "/mnt/itw/release_in_the_wild"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--root", default=None, help="default per itw: /mnt/itw/release_in_the_wild")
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
