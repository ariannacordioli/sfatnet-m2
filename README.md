# sfatnet-m2

Replicazione di SFATNet-4 (Negroni et al., arXiv:2601.14850) per il progetto M2 del corso *Trends and Applications of Computer Vision*, con due estensioni:

- **gap 1**: robustezza a codec, perdita di pacchetti e rumore (data augmentation, consistenze pulito/degradato);
- **gap 2**: voicing a 3 classi (voiced, unvoiced, silenzio) e analisi del silenzio;
- **combinato** (`R12_mix50`): gap 1 + gap 2 nello stesso modello.

`main` contiene baseline, gap 1, gap 2, run combinato e tutti i risultati in `results/`. Checkpoint e dati non sono versionati.

## Requisiti

- Linux con GPU NVIDIA (sviluppato su Azure, Tesla T4 16 GB, 8 vCPU) e CUDA 12.1
- conda
- circa 120 GB liberi per ASVspoof 5 (train, dev, eval), più circa 21 GB per la cache dei codec del gap 1 e circa 30 GB per i dataset fuori dominio

## Installazione

```bash
git clone https://github.com/ariannacordioli/sfatnet-m2.git
cd sfatnet-m2

conda env create -f environment.yml
conda activate sfatnet
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip install pytest
```

### ffmpeg statico (solo gap 1)

Il ffmpeg di conda non ha gli encoder Speex e AMR. Per l'augmentation del gap 1 serve un ffmpeg statico, da mettere nel `PATH` in ogni nuova shell:

```bash
python -m pip install imageio-ffmpeg==0.6.0
mkdir -p ~/ffbin
ln -sf "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" ~/ffbin/ffmpeg
export PATH=~/ffbin:$PATH
```

### Verifica

```bash
python -m pytest -q tests/
```

## Dati

### ASVspoof 5

```bash
bash scripts/setup_data.sh            # protocolli + train + dev in /mnt/asvspoof5
bash scripts/setup_data.sh eval       # partizione eval
ln -sfn /mnt/asvspoof5/flac_E_eval /mnt/asvspoof5/flac_E
python scripts/build_manifests.py     # data/manifests/train_dev.csv ed eval.csv
```

`setup_data.sh` è riprendibile: salta i file già scaricati ed estratti.

### Etichette

```bash
python scripts/extract_labels.py --workers 8    # F0/F1/F2 e voicing: data/processed/train_dev_{F,V}.npy
python scripts/extract_silence.py --workers 8   # gap 2, 3 classi: data/processed/train_dev_vus_{F,V}.npy
```

Entrambi lavorano a blocchi riprendibili. Non rigenerare `train_dev.csv` dopo aver estratto le etichette: seguono l'ordine del manifest.

### Dataset fuori dominio

```bash
# In-the-Wild (circa 8 GB)
sudo mkdir -p /mnt/itw && sudo chown $USER:$USER /mnt/itw
python -c "from huggingface_hub import hf_hub_download as d; d('mueller91/In-The-Wild', 'release_in_the_wild.zip', repo_type='dataset', local_dir='/mnt/itw')"
unzip -q /mnt/itw/release_in_the_wild.zip -d /mnt/itw
python scripts/make_ood_manifest.py --dataset itw    # 31779 file | 19963 real | 11816 fake

# FakeOrReal, versione for-norm, split di test
sudo mkdir -p /mnt/for && sudo chown $USER:$USER /mnt/for
cd /mnt/for && wget -c https://bil.eecs.yorku.ca/share/for-norm.tar.gz && tar -xzf for-norm.tar.gz && cd -
python scripts/make_ood_manifest.py --dataset for    # 4634 file | 2264 real | 2370 fake
```

Sulla VM Azure `/mnt` si azzera a ogni deallocazione: i dataset e la cache dei codec vanno ripristinati. La home (codice, ambiente, `data/manifests`, `data/processed`, `outputs/`) resta.

## Uso

Tutti i training e le estrazioni lunghe vanno lanciati dentro `tmux`. Un training si riprende da `outputs/<run>/last.pt` rilanciando lo stesso comando.

### Training

```bash
# baseline (fedele al paper)
python scripts/train.py --amp --workers 8 --out outputs/baseline

# gap 1: cache dei codec ADD-C (una volta), poi fine-tuning dalla baseline
python scripts/build_codec_cache.py --family addc --out /mnt/asvspoof5/cache/addc_train_dev.npy --workers 7
python scripts/train_gap1.py --init outputs/baseline/best.pt --amp --workers 8 --epochs 15 --out outputs/R_mix50 \
  --set augment.paired=false augment.p=0.5 augment.addc.cache=/mnt/asvspoof5/cache/addc_train_dev.npy

# gap 2: voicing a 3 classi (G2_vus) e controllo a 2 classi (G2_control)
python scripts/train_gap2.py --config configs/gap2_vus.yaml --labels data/processed/train_dev_vus \
  --init outputs/baseline/best.pt --amp --workers 8 --epochs 15 --out outputs/G2_vus
python scripts/train_gap2.py --config configs/gap2_vus.yaml --labels data/processed/train_dev \
  --init outputs/baseline/best.pt --amp --workers 8 --epochs 15 --out outputs/G2_control --set voicing.num_classes=2

# combinato (R12_mix50)
python scripts/train_gap1.py --config configs/gap12.yaml --labels data/processed/train_dev_vus \
  --init outputs/baseline/best.pt --amp --workers 8 --epochs 15 --out outputs/R12_mix50 \
  --set augment.paired=false augment.p=0.5 augment.addc.cache=/mnt/asvspoof5/cache/addc_train_dev.npy
```

Gli altri run del gap 1 cambiano solo i `--set`:
- `R0_control`: `augment.paired=false augment.p=0.0`;
- `R5_full`: coppie con consistenze, `"cons.ramp=[1,5]"` più la cache.

Non riusare una cartella `--out` con un config diverso.

### Valutazione

```bash
# ASVspoof 5: EER/AUC per condizione (clean, C01–C11) e reliance voiced/unvoiced
python scripts/evaluate.py --config configs/gap12.yaml --ckpt outputs/R12_mix50/best.pt --name R12_mix50

# fuori dominio: stesso script con un altro manifest (nomi itw_<run>, for_<run>)
python scripts/evaluate.py --config configs/gap12.yaml --ckpt outputs/R12_mix50/best.pt \
  --manifest data/manifests/itw.csv --name itw_R12_mix50
```

`evaluate.py` sovrascrive `outputs/<run>/eval_scores.csv`: copiarlo prima di valutare un altro dataset.

Config da usare per ogni modello:

| Modello | Config |
| --- | --- |
| baseline, G2_control | `configs/baseline.yaml` |
| R0_control, R_mix50, R5_full | `configs/gap1_robustness.yaml` |
| G2_vus | `configs/gap2_vus.yaml` |
| R12_mix50 | `configs/gap12.yaml` |

Altre analisi:

| Script | Cosa produce |
| --- | --- |
| `evaluate_synth.py` | EER su degradazioni sintetiche (ADD-C con perdita di pacchetti, RawBoost, rumore) |
| `make_table2.py` | EER per condizione o per famiglia di codec, con bootstrap (`--boot`) |
| `grad_conflict.py` | coseno tra i gradienti su audio pulito e degradato |
| `analyze_vus.py` | reliance a 3 classi (silenzio dall'energia del segnale) |
| `voicing_confusion.py` | matrice di confusione del voicing sulla validazione |
| `silence_removal.py` | ΔEER rimuovendo il silenzio o la stessa quantità di parlato (`--extra` per modelli aggiuntivi) |
| `dump_ood.py` | score, attenzione e voicing per file su un dataset fuori dominio |
| `silence_stats.py` | statistiche del silenzio per scegliere la soglia |
| `gap2_summary.py`, `plot_reliance.py` | tabelle e figure riassuntive del gap 2 |

## Struttura del repository

```text
sfatnet-m2/
├── CLAUDE.md                   regole del progetto e assunzioni dichiarate
├── environment.yml             ambiente conda (python 3.10, ffmpeg)
├── requirements.txt            dipendenze pip (torch escluso)
├── pyproject.toml
├── configs/
│   ├── baseline.yaml           iperparametri del paper
│   ├── gap1_robustness.yaml    gap 1: augmentation (ADD-C, RawBoost, rumore) e consistenze
│   ├── gap1_eval_realnoise.yaml  gap 1: valutazione con rumore reale (non usata nei risultati)
│   ├── gap2_vus.yaml           gap 2: voicing a 3 classi, soglia del silenzio
│   └── gap12.yaml              combinato: gap1_robustness + voicing a 3 classi
├── scripts/
│   ├── setup_data.sh, download_data.py, build_manifests.py   dati ASVspoof 5
│   ├── extract_labels.py, extract_silence.py                 etichette
│   ├── make_ood_manifest.py                                  In-the-Wild, FakeOrReal
│   ├── build_addc_manifest.py, build_codec_cache.py          gap 1: codec
│   ├── train.py, train_gap1.py, train_gap2.py                training
│   ├── evaluate.py, evaluate_synth.py, make_table2.py        valutazione
│   └── grad_conflict.py, analyze_vus.py, voicing_confusion.py, silence_removal.py,
│       silence_stats.py, dump_ood.py, gap2_summary.py, plot_reliance.py   analisi
├── src/sfatnet/
│   ├── models/                 encoders.py, decoders.py, sfatnet4.py
│   ├── data/                   preprocessing.py, labels.py, dataset.py,
│   │                           augment.py, addc.py, rawboost.py (gap 1)
│   ├── losses.py, metrics.py, explain.py, utils.py, overrides.py
│   ├── consistency.py          gap 1: consistenze pulito/degradato
│   └── gap2.py                 gap 2: caricamento parziale, silenzio, analisi fuori dominio
├── tests/                      test_model.py, test_gap1.py, test_gap2.py
├── results/                    tabelle CSV e figure (versionate)
└── data/                       manifests/, processed/, raw/ (non versionate)
```

## Risultati

Tutti in `results/`, con il nome del run come prefisso:

| File | Contenuto |
| --- | --- |
| `<run>_eval.csv`, `<run>_reliance.csv` | ASVspoof 5: EER/AUC per condizione, reliance voiced/unvoiced |
| `<run>_vus_reliance.csv`, `<run>_voicing_confusion.csv` | reliance a 3 classi, confusione del voicing |
| `<run>_synth.csv` | degradazioni sintetiche |
| `itw_<run>_*`, `for_<run>_*` | In-the-Wild e FakeOrReal |
| `table2_condition.csv`, `table2_family.csv` | EER per codec con bootstrap |
| `grad_conflict*.csv` | diagnostica dei gradienti |
| `gap2_*`, `gap12_silence_removal*` | statistiche del silenzio, rimozione del silenzio, tabella riassuntiva del gap 2 |
| `P*_small_*` | run pilota del gap 1 (sottoinsieme) |
| `figures/` | figure in PDF e PNG |

Run: `baseline`, `R0_control`, `R_mix50`, `R5_full` (gap 1), `G2_control`, `G2_vus` (gap 2), `R12_mix50` (combinato).

## Branch

- `main`: versione finale (baseline + gap 1 + gap 2 + combinato)
- `gap1`, `gap2`: storia di lavoro dei due gap
- `gap12`: integrazione dei due gap, da cui è stato fatto il merge su `main`