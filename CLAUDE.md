# CLAUDE.md: regole del progetto sfatnet-m2

## Contesto
- Corso: Trends and Applications of Computer Vision (A.A. 2026/2027). Progetto M2, "Interpretable synthetic speech detection".
- Obiettivo: replicare SFATNet-4 (Negroni et al., arXiv:2601.14850) e colmare due gap:
  - gap 1: robustezza a compressione, rumore e canali di comunicazione;
  - gap 2: distinguere parlato voiced, unvoiced e silenzio.
- Gruppo di 2 persone, un branch ciascuna. Lingua di lavoro: italiano.

## Scadenze (dalle slide del corso)
- 25/11 e 27/11: presentazione "related work + project status" (max 20 min).
- 04/12: incontro in progress (aiuto, non valutazione).
- 09/12: report di 5 pagine (references escluse), inviato via email ai due docenti.
- 16/12 e 18/12: discussione finale (max 20 min), con dimostrazione.
- Valutazione: 40 + 20 + 40 punti. Il finale premia replicazione corretta, analisi critica ed elemento di innovazione oltre la replicazione. Tutti i membri contribuiscono.

## Regole inviolabili
1. La baseline è fedele al paper e i valori di `configs/baseline.yaml` non si modificano. Ogni novità sta dietro un interruttore del config con default uguale al comportamento del paper (sezione Interfacce) e si attiva solo nei config dei gap (`gap1_*.yaml`, `gap2_*.yaml`).
2. Ogni dettaglio non specificato dal paper è un'assunzione: va elencata qui sotto e dichiarata nel report. Niente assunzioni silenziose.
3. Confronti equi: baseline e gap usano lo stesso split (seed 0, 90/10), la stessa precisione (AMP fp16), lo stesso protocollo di valutazione e lo stesso criterio di arresto.
4. Nessuna data augmentation nella baseline. L'augmentation (codec, rumore) compare solo nel gap 1, in `src/sfatnet/data/augment.py`, ed è applicata solo al training.
5. Etichette: 0 = real (bonafide), 1 = fake (spoof). Classe positiva = fake. Score = P(fake).
6. Metriche: EER e AUC in %. Soglia = EER. L'analisi voiced/unvoiced usa solo campioni classificati correttamente.
7. Riproducibilità: seed nel config. Ogni run scrive `run.json` (config, argomenti, commit git, flag git dirty). Fare commit PRIMA di lanciare un training lungo.
8. Mai committare dati, checkpoint, token o password. `data/` e `outputs/` sono ignorate da git. `results/` (tabelle CSV e figure leggere) è versionata.
9. Non riusare una cartella `--out` con un config diverso: la ripresa automatica caricherebbe un checkpoint incompatibile.

## Assunzioni dichiarate (baseline)
- Eq. (4): range = sigmoid * (F_max - F_min) + F_min (la formula estratta dal paper non produce i range dichiarati).
- Posizione: encoding sinusoidale non appreso (coerente con i 41.8M parametri dichiarati).
- STFT: finestra di Hann, n_fft 512, hop 256, center=False; 257 bin ridotti a 256 scartando il bin di Nyquist; log(max(|X|, 1e-8)).
- Transformer: pre-LN, GELU, nessun dropout, bias su qkv. Il predittore P usa 6 teste da 64 (dim interna 384).
- Preprocessing: trim del silenzio ai bordi con librosa top_db=30; pad per ripetizione o troncamento dall'inizio a 33024 campioni; picco normalizzato a 1.0.
- Etichette per frame: pYIN (fmin 60, fmax 400, frame 512, hop 256, center=False) e Burg di Parselmouth (time_step 0.016, window_length 0.032). Frame voiced = F0 valido. Frame con F1/F2 non definiti esclusi dalla MSE. Etichette fuori dal range del modello (circa 8.5% F1 e 5.3% F2 su 200 file) lasciate invariate.
- Split casuale 90/10 su train+dev uniti, prima dell'oversampling. Oversampling per ripetizione della classe real, solo nel train.
- AdamW (weight decay di default), ReduceLROnPlateau (patience 10, factor di default 0.1), early stopping su val loss totale (patience 20), massimo 100 epoche.
- Training: AMP fp16 e gradient accumulation 2 x 128 = 256 (GPU T4 da 16 GB). Il paper non specifica la precisione numerica.

## Assunzioni dichiarate (gap 2)
- Silenzio: frame senza F0 valido e con RMS (frame 512, hop 256, center=False, finestra rettangolare) sotto l'RMS massimo del file − 30 dB. Il valore sta in `voicing.silence_db` (`configs/gap2_vus.yaml`); 40 dB è un'ablazione. Scelta motivata da `results/gap2_silence_stats.csv` (a 30 dB circa 12% dei frame, a 40 dB la classe diventa rara) e coerente con `trim_db: 30`.
- Voiced = F0 valido (pYIN), come nel paper; ha la precedenza sul silenzio. Unvoiced = il resto.
- Codifica: 0 = unvoiced, 1 = voiced, 2 = silenzio.
- Limite noto: le fricative deboli possono essere etichettate come silenzio.
- Rischio di scorciatoia (Müller et al.): i real hanno più silenzio dei fake; la sola frazione di silenzio dà AUC circa 57 (score = −silenzio). Debole, ma da controllare.
- Analisi post-hoc della baseline (`scripts/analyze_vus.py`): voiced da V̂ del modello, silenzio dall'energia del wav; sottoinsieme fisso di 10k file dell'eval clean (seed del config), soglia = EER su quel sottoinsieme.
- Protocollo di training a 15 epoche, come il gap 1: l'early stopping non scatta; `best.pt` è scelto sulla val loss.
- Con 3 classi il termine del voicing è una CE (non più la BCE): la scala della loss totale cambia, quindi i valori di loss non sono confrontabili con la baseline.
- Confronto con una run di controllo a 2 classi con lo stesso protocollo (15 epoche, stesso split, AMP), così la differenza dipende solo dalla classe silenzio.
- Risultati del gap 2 con nomi `G2_*`.
- `reliance_vus` su un modello a 3 classi: voiced dall'argmax, silenzio sempre dalla regola dell'energia (stessa definizione della baseline).
- Protocollo come il gap 1: fine-tuning dal best.pt della baseline (--init), 15 epoche, lr 1e-4 (config). Con 3 classi V_dec.lin (1 → 3 uscite) è reinizializzata; tutti gli altri pesi partono dalla baseline. G2_control (2 classi) usa lo stesso protocollo: è la baseline addestrata per altre 15 epoche alle stesse condizioni.

## Assunzioni dichiarate (gap 2, fase 3: fuori dominio)
- In-the-Wild: `meta.csv` (file,speaker,label); bona-fide = 0, spoof = 1. Tutti i 31.779 file (`--n 0`), nessun filtro per speaker; stesso preprocessing della baseline (mono, ricampionamento a 16 kHz se serve, trim, 33024 campioni, picco 1.0).
- FakeOrReal: versione for-norm (16 kHz mono), solo lo split `testing` (4.634 file: real = 0, fake = 1, etichetta dalla cartella; nomi dei file ripetuti tra le classi). Tutti i file (`--n 0`). Il paper non indica la versione: scelta dichiarata. I nomi `*_silence.wav` indicano che FoR ha già rimosso il silenzio.
- Soglia = EER calcolata sul dataset stesso (come `analyze_vus.py`), non quella di ASVspoof 5.
- `results/ood/<name>.npz`: `sil` è la sola bassa energia (regola delle etichette, `silence_db` 30) senza la precedenza del voiced; il silenzio di `reliance_vus` è `sil & (v_hat != 1)`. I `.npz` non sono versionati.
- Confronto della figura: ASVspoof 5 = sottoinsieme clean da 10k file; In-the-Wild = tutto il dataset.

## Struttura e responsabilità
- `src/sfatnet/data/`: `preprocessing.py` (audio e STFT), `labels.py` (F0, F1, F2, voicing), `dataset.py`, `augment.py` (solo gap 1).
- `src/sfatnet/models/`: `encoders.py` (E_X, E_Phi), `decoders.py` (multiformant, voicing, synthesis predictor), `sfatnet4.py`.
- `src/sfatnet/`: `losses.py`, `metrics.py`, `explain.py`, `utils.py`.
- `scripts/`: sottili, solo riga di comando. La logica riusabile sta in `src/sfatnet`. Nessuna logica del progetto nei notebook.
- Dati: `data/manifests/*.csv` con colonne `path,label,condition`; `data/processed/` con etichette F0/F1/F2/voicing.

## Ambiente operativo (VM Azure con GPU T4 16 GB, 8 vCPU)
- `/mnt` è temporaneo: si azzera a ogni deallocazione. Il dataset sta in `/mnt/asvspoof5`: ripristino con `bash scripts/setup_data.sh` (circa 9 min), partizione eval con `bash scripts/setup_data.sh eval`. La home (codice, conda, manifests, processed, outputs) persiste.
- Training ed estrazioni sempre dentro `tmux`, con `--workers 8`.
- Estrazione etichette: a blocchi da 10.000, riprendibile. Non rigenerare `train_dev.csv` dopo aver iniziato: blocchi ed etichette seguono l'ordine del manifest.
- Training: `python scripts/train.py --amp --workers 8`. Si riprende da `outputs/<run>/last.pt` rilanciando lo stesso comando. Misura: circa 22 min per epoca con AMP.

## Fasi successive
- Valutazione baseline: `setup_data.sh eval`, `build_manifests.py` (crea `eval.csv` con `condition`), poi `evaluate.py`. Riferimenti del paper (ASVspoof 5): clean EER 4.41, AUC 98.89. Per codec, EER %: Encodec 29.2, MP3 40.9, M4A 21.8, Opus 28.2, AMR 34.2, Speex 32.0.
- Gap 1: `configs/gap1_robustness.yaml`, augmentation solo nel training, valutazione per codec e confronto con la baseline in `results/`.
- Gap 2: `configs/gap2_vus.yaml`. Modifiche confinate a `labels.py` (etichetta a 3 classi), VoicingDecoder (3 uscite), loss ed `explain.py`. La definizione operativa di silenzio è decisa (sezione "Assunzioni dichiarate (gap 2)").

## Git
- `main` = baseline verificata. Ogni persona lavora sul proprio branch. `git pull` prima di iniziare, `git push` a fine sessione.
- Non modificare file della baseline sul proprio branch senza concordarlo. Merge su `main` solo con risultati in `results/`.

## Stile del codice e dell'assistente
- Codice minimo indispensabile, chiaro, con commenti in italiano.
- Risposte in italiano. Giustificare ogni scelta in modo chiaro, rigoroso e semplice, con riferimento al paper. Dichiarare le incertezze. Non inventare numeri.
- In chat, quando viene chiesto del codice, fornire solo il codice, senza creare file.
- Prima di introdurre una novità rispetto al paper, chiedere conferma esplicita.

## Interfacce (contratto tra baseline e gap)
Non rinominare né cambiare forma o tipo di queste chiavi senza aggiornare tutti i consumatori: dataset, modello, `losses.py`, `train.py`, `evaluate.py`, `explain.py` e `tests/`.

### Batch del Dataset (`SpoofDataset`, dopo il collate: prima dimensione B)
| chiave | forma e tipo | contenuto |
|---|---|---|
| `wav` | (B, 33024) float32 | segnale preprocessato: trim, lunghezza fissa, picco 1.0 |
| `y` | (B,) long | 0 = real, 1 = fake |
| `F` | (B, 128, 3) float32 | [F0, F1, F2] in Hz, NaN dove non definito (solo con etichette) |
| `V` | (B, 128) bool | frame voiced (solo con etichette). Con `num_classes: 3`: int8, 0 unvoiced, 1 voiced, 2 silenzio |

- Log-magnitudo e fase non sono nel batch: li calcola il modello con `stft_features` (`data/preprocessing.py`), sulla GPU.
- Non esiste una maschera esplicita dei formanti: la loss usa `(V == 1) & isfinite(F)` (vale sia per V bool sia per V int8 a 3 classi).
- Senza etichette (valutazione) il batch contiene solo `wav` e `y`.

### Output del modello (`SFATNet4.forward`: dizionario)
| chiave | forma | contenuto |
|---|---|---|
| `y_logit` | (B,) | logit di fake. P(fake) = sigmoid(y_logit); non è la probabilità ŷ del paper |
| `F` | (B, 128, 3) | traiettorie in Hz entro i range fisiologici (Eq. 4) |
| `v_logit` | (B, 128) | logit voiced (con `voicing.num_classes: 2`); (B, 128, 3) con `num_classes: 3` |
| `w` | (B, 128) | pesi di attenzione per frame, sommano a 1 |

### Schema della config (`configs/*.yaml`)
- Chiavi piatte (sezione 3.2 del paper) più due sezioni di interruttori. `load_config` restituisce un namespace: `cfg.D`, `cfg.augment.enabled`, `cfg.voicing.num_classes`.
- `augment.enabled: false`: se `true`, `data/augment.py` applica codec e rumore, solo nel training (gap 1).
- `voicing.num_classes: 2`: voiced/unvoiced come nel paper. Con `3` si aggiunge il silenzio (gap 2): `V` (B,128) int8, `v_logit` (B,128,3).
- `voicing.silence_db`: solo in `gap2_vus.yaml` (30). Letta da `labels.silence_mask`; assente in `baseline.yaml`.
- Con i default (quelli di `baseline.yaml`) il comportamento deve essere identico a quello del paper. `tests/test_model.py` verifica i default.
- Gap 2: `labels.py` legge `voicing.num_classes` e `voicing.silence_db`; `VoicingDecoder`, `refine_formants`, `losses.py` ed `explain.py` gestiscono le 3 classi. `dataset.py` e `train.py` non cambiano: il gap 2 si addestra con `scripts/train_gap2.py` e `--labels data/processed/train_dev_vus`.
