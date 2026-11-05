# sfatnet-m2

```text
sfatnet-m2/
├── README.md                  # setup, comandi per riprodurre, risultati
├── LICENSE
├── .gitignore
├── environment.yml            # ambiente conda (quello del setup)
├── requirements.txt           # dipendenze pip con versioni fissate
├── configs/
│   ├── baseline.yaml          # iperparametri della baseline (sez. 3.2 del paper)
│   ├── gap1_robustness.yaml   # baseline + augmentation codec/rumore
│   └── gap2_vus.yaml          # voiced / unvoiced / silenzio
├── scripts/                   # punti di ingresso da riga di comando
│   ├── download_data.py
│   ├── build_manifests.py     # crea i file CSV con percorsi, etichette, split
│   ├── extract_labels.py      # F0, F1, F2, voicing (pYIN, Parselmouth)
│   ├── train.py
│   └── evaluate.py
├── src/sfatnet/               # codice riutilizzabile (libreria)
│   ├── data/
│   │   ├── dataset.py         # Dataset PyTorch
│   │   ├── preprocessing.py   # resample 16 kHz, trim, normalizzazione, STFT
│   │   ├── labels.py          # estrazione/allineamento etichette ai 128 frame
│   │   └── augment.py         # codec e rumore (gap 1)
│   ├── models/
│   │   ├── encoders.py        # encoder magnitudo e fase
│   │   ├── decoders.py        # multiformant, voicing, synthesis predictor
│   │   └── sfatnet4.py        # modello completo
│   ├── losses.py              # BCE + BCE + MSE sulle sole frame voiced
│   ├── metrics.py             # EER, AUC
│   ├── explain.py             # pesi di attenzione, % voiced/unvoiced
│   └── utils.py               # seed, logging, caricamento config
├── tests/                     # test rapidi (shape, loss, metriche)
├── notebooks/                 # solo esplorazione, non logica del progetto
├── results/                   # tabelle CSV e figure leggere (versionate)
├── report/                    # sorgenti del report da 5 pagine
├── data/                      # IGNORATA da git (tranne .gitkeep)
│   ├── raw/                   # dataset scaricati
│   ├── processed/             # etichette e cache (.npy)
│   └── manifests/             # CSV degli split
└── outputs/                   # checkpoint e log (IGNORATA da git)
```
