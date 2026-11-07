import argparse
import os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/mnt/asvspoof5")
ap.add_argument("--out", default="data/manifests")
a = ap.parse_args()


def read(tsv, flac_dir, with_codec=False):
    rows = []
    with open(tsv) as f:
        for line in f:
            p = line.split()
            assert ("spoof" in p) != ("bonafide" in p), f"riga inattesa: {line}"
            r = {"path": f"{flac_dir}/{p[1]}.flac", "label": int("spoof" in p)}   # 0 real, 1 fake
            if with_codec:
                r["condition"] = "clean" if p[3] == "-" else p[3]
            rows.append(r)
    df = pd.DataFrame(rows)
    missing = int((~df["path"].map(os.path.exists)).sum())
    print(f"{os.path.basename(tsv)}: {len(df)} righe | real {(df.label == 0).sum()} | "
          f"fake {(df.label == 1).sum()} | file mancanti {missing}")
    assert missing == 0, "ci sono file nel protocollo che non esistono su disco"
    return df


os.makedirs(a.out, exist_ok=True)

# train + dev uniti (il paper li fonde e poi splitta 90/10)
tr = read(f"{a.root}/ASVspoof5.train.tsv", f"{a.root}/flac_T")
dv = read(f"{a.root}/ASVspoof5.dev.track_1.tsv", f"{a.root}/flac_D")
pd.concat([tr, dv], ignore_index=True).to_csv(f"{a.out}/train_dev.csv", index=False)

# eval (solo se già scaricata): 'condition' = clean oppure id del codec
if os.path.isdir(f"{a.root}/flac_E"):
    ev = read(f"{a.root}/ASVspoof5.eval.track_1.tsv", f"{a.root}/flac_E", with_codec=True)
    ev.to_csv(f"{a.out}/eval.csv", index=False)
    print(ev["condition"].value_counts())
else:
    print("flac_E non presente: eval.csv non creato (serve: bash scripts/setup_data.sh eval)")