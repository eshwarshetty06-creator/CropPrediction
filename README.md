# Crop Prediction (Random Forest Regression)

A simple, end-to-end machine learning project that analyzes 60 years of Indian agricultural data (`1966-67` to `2025-26`) and predicts annual crop **Yield** and **Production** using **Random Forest Regression**.

## Project Pipeline

1. **`01_eda.py`** — Performs Exploratory Data Analysis (EDA) on `cropdataset.csv`, checks missing values/data quality, and saves charts in `eda_plots/`.
2. **`02_prepare_data.py`** — Filters annual `Total` records, removes 8 aggregate categories, reshapes wide columns into `clean_crop_data.csv` (`26` individual crops).
3. **`03_train_model.py`** — Trains one `RandomForestRegressor` per crop to predict year-over-year changes, evaluates on `2014–2025` against a previous-year baseline, and saves `crop_models.pkl`.
4. **`04_predict.py`** — Interactive CLI script that predicts future `Yield` and `Production` for a chosen crop and year.

## How to Run

```bash
python 01_eda.py
python 02_prepare_data.py
python 03_train_model.py
python 04_predict.py
```
