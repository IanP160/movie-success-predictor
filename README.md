# Movie Success Predictor (TMDB 5000)

This project trains a **5-tier movie “success” classifier** (Flop → Blockbuster) using the TMDB 5000 Movies + Credits dataset.

## What it does
- Loads `tmdb_5000_movies.csv` + `tmdb_5000_credits.csv`
- Cleans rows with non-positive budget/revenue and bad dates
- Engineers features:
  - season (release month → season)
  - inflation-adjusted budget (simple bucketed factors)
  - cast / director / writer historical revenue scores (top-billed cast, crew roles)
  - production proxy (budget_adj × runtime)
- Trains a **RandomForestClassifier** and reports accuracy + confusion matrix.

## Repo structure
```
.
├── notebooks/Movies-4.ipynb
├── src/
│   ├── pipeline.py
│   ├── train.py
│   └── utils.py
├── data/                # put the CSVs here (not committed)
├── requirements.txt
└── .gitignore
```

## Dataset
Download the TMDB 5000 dataset (two CSVs) and place them here:
- `data/tmdb_5000_movies.csv`
- `data/tmdb_5000_credits.csv`

> Note: the dataset is commonly distributed via Kaggle; don’t commit it if licensing/size is an issue.

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate  # (Windows: .venv\Scripts\activate)

pip install -r requirements.txt

python -m src.train \
  --movies data/tmdb_5000_movies.csv \
  --credits data/tmdb_5000_credits.csv \
  --out models
```

Outputs:
- `models/rf_model.joblib`
- `models/label_encoder.joblib`

## Notes / limitations
- The “historical revenue scores” are computed from the same dataset; for a stricter ML setup, compute them only from the training split to avoid leakage.
- Inflation adjustment uses a small hand-made factor table (easy to swap with CPI-based adjustments later).
