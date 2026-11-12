import argparse
import os
import re
import sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="cartella dove avete estratto ADD-C.zip")
ap.add_argument("--out", default="data/manifests/addc.csv")
ap.add_argument("--no-check", action="store_true", help="salta il controllo dei conteggi del paper")
a = ap.parse_args()

# ATTENZIONE: la struttura interna di ADD-C.zip non l'ho potuta verificare. Condizione, classe e codec vengono
# dedotti dal percorso; il controllo finale confronta i conteggi con quelli del paper e si ferma se non tornano.
rows = []
for dp, _, fs in os.walk(a.root):
    for f in fs:
        if not f.lower().endswith((".wav", ".flac")):
            continue
        p = os.path.join(dp, f)
        rel = os.path.relpath(p, a.root).lower()
        c = set(re.findall(r"(?<![a-z0-9])c([0-5])(?![0-9])", rel))
        fake, real = bool(re.search(r"fake|spoof", rel)), bool(re.search(r"real|bona|genuine", rel))
        codec = next((k for k in ("amr", "evs", "ivas", "opus", "speex", "silk") if k in rel), "")
        rows.append({"path": p, "label": 1 if fake and not real else 0 if real and not fake else -1,
                     "condition": ("clean" if c == {"0"} else f"C{c.pop()}") if len(c) == 1 else "?", "codec": codec})
df = pd.DataFrame(rows)
print(f"file audio trovati: {len(df)}")
print(df.groupby(["condition", "label"]).size().unstack(fill_value=0))

# conteggi del paper (Tab. III e README del dataset): C0 = 2000 real + 2000 fake; C1..C5 = 12000 + 12000
exp = {"clean": 2000, **{f"C{i}": 12000 for i in range(1, 6)}}
ok = (df["label"] >= 0).all() and (df["condition"] != "?").all() and all(
    ((df.condition == c) & (df.label == l)).sum() == n for c, n in exp.items() for l in (0, 1))
if not ok and not a.no_check:
    print("\nI conteggi NON coincidono con il paper: la struttura delle cartelle non è quella che ho assunto.")
    print("Primi percorsi:", *df["path"].head(8).str.replace(a.root, "", regex=False), sep="\n  ")
    sys.exit("Mandatemi l'output di:  find <root> -maxdepth 3 | head -50   e adatto lo script.")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
df[["path", "label", "condition", "codec"]].to_csv(a.out, index=False)
print("scritto", a.out)