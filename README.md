# google-kaggle-competition

Workspace for a Kaggle competition.

## Layout

| Folder | Purpose |
|---|---|
| `data/raw/` | Original competition files (not committed) |
| `data/processed/` | Cleaned / feature-engineered data (not committed) |
| `notebooks/` | EDA and experiments |
| `src/` | Reusable code: features, training, inference |
| `models/` | Saved model weights (not committed) |
| `submissions/` | Submission CSVs (not committed) |

## Getting the data

```bash
pip install -r requirements.txt
# put your API token at ~/.kaggle/kaggle.json (from kaggle.com → Settings → API)
kaggle competitions download -c <competition-slug> -p data/raw
unzip data/raw/*.zip -d data/raw
```
