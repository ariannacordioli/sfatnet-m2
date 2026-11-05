# sfatnet-m2

## Installazione

conda env create -f environment.yml && conda activate sfatnet
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

## Project Structure

```text
sfatnet-m2/
├── configs/baseline.yaml
├── pyproject.toml                  
├── scripts/
│   ├── extract_labels.py
│   ├── train.py
│   ├── evaluate.py
│   ├── download_data.py            
│   └── build_manifests.py          
├── src/sfatnet/
│   ├── __init__.py
│   ├── utils.py
│   ├── losses.py
│   ├── metrics.py
│   ├── explain.py
│   ├── data/   preprocessing.py  labels.py  dataset.py
│   └── models/ encoders.py  decoders.py  sfatnet4.py
└── tests/test_model.py
```
