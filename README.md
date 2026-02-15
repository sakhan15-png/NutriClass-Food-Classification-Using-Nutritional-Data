
# NutriClass — Food Classification Using Nutritional Data

A **run-ready** machine learning project that classifies **food name** from tabular nutrition features (calories, protein, carbs, fat, sugar, fiber, sodium).

## What you get
- Clean Python project structure
- Synthetic dataset to run immediately (`data/sample_foods.csv`)
- Preprocessing + training + evaluation scripts
- Saved best model + metrics + confusion matrix plot
- Simple Streamlit demo app

## Quickstart
```bash
# 1) Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
. .venv/Scripts/Activate.ps1
# macOS/Linux
python -m venv .venv
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run E2E pipeline
python src/data_prep.py --config config/config.yaml
python src/train.py --config config/config.yaml
python src/evaluate.py --config config/config.yaml

# 4) Try a prediction (CLI)
python src/predict.py --config config/config.yaml   --input '{"calories":165, "protein_g":31, "carbs_g":0, "fat_g":4, "sugar_g":0, "fiber_g":0, "sodium_mg":74}'

# 5) Launch the demo UI
streamlit run app/app.py
```

### Replace dataset (optional)
Place your CSV at `data/your_file.csv` and update `paths.raw_data` in `config/config.yaml`. Ensure it has the same columns as in the sample. Missing values/duplicates/outliers are handled for you.

## Project layout
```
NutriClass/
├─ app/
│  └─ app.py              # Streamlit demo
├─ config/
│  └─ config.yaml         # Paths and feature settings
├─ data/
│  └─ sample_foods.csv    # Synthetic starter dataset
├─ models/                # Saved artefacts (.joblib)
├─ reports/               # Metrics, confusion matrix
├─ src/
│  ├─ data_prep.py        # Cleaning, splitting, scaling
│  ├─ train.py            # Model selection & training
│  ├─ evaluate.py         # Test evaluation
│  ├─ predict.py          # CLI prediction
│  └─ utils.py            # Helpers
├─ requirements.txt
└─ README.md
```

## Notes
- XGBoost is optional; if not installed, the script skips it automatically.
- All random seeds are fixed for reproducibility.


**Good news:** A baseline model is already pre-trained and saved in `models/`. You can directly run the Streamlit app (Step 5) without re-training.