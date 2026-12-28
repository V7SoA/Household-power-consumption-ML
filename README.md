
# Household Power Consumption Prediction

This project predicts `Global_active_power` (kW) with the ten required
regression algorithms. It supports the original semicolon-delimited UCI
`household_power_consumption.txt` file and the provided
`data/household_power_consumption.csv`.

## Setup on Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project currently prefers `data/household_power_consumption.txt` when it
exists and otherwise uses `data/household_power_consumption.csv`. You can also
pass a path explicitly when training.

## Train, validate, and compare

```powershell
python main.py
```

Optional arguments:

```powershell
python main.py --data data\household_power_consumption.txt --max-rows 10000
```

Rows remain chronological. The project keeps at most 10,000 evenly spaced
observations by default, uses the earliest 80% for training and the latest 20%
for testing, and runs three-fold `TimeSeriesSplit` cross-validation inside the
training portion. Imputation and scaling happen inside each model pipeline.
The best model is selected by mean cross-validation RMSE, not the held-out test
set, so test data is reserved for final evaluation.

## Launch the Streamlit interface

```powershell
streamlit run app.py
```

The app shows dataset summaries and EDA plots, displays the saved comparison,
lets you train all models, and predicts from a selected model and time of day.
Prediction inputs use the same engineered feature order as training.

## Algorithms

1. Linear Regression (one time-of-day feature)
2. Multiple Linear Regression
3. Polynomial Regression
4. Ridge Regression
5. Lasso Regression
6. Decision Tree Regression
7. Random Forest Regression
8. Support Vector Regression
9. Gradient Boosting Regression
10. XGBoost Regression

## Leakage and limitations

The model uses only time-of-day features. It deliberately excludes
`Global_intensity`, sub-metering values, and other same-interval electrical
measurements because they can reveal the target. If a data file has a date,
observations are ordered by date and time; a time-only CSV preserves its
original row order using time-of-day. Time-only input cannot represent
day-to-day or seasonal effects.

## Project layout

```text
data/household_power_consumption.csv
src/
  data_loader.py
  preprocessing.py
  feature_engineering.py
  eda.py
  models.py
  train.py
  evaluate.py
  logger.py
  exceptions.py
results/
  model_comparison.csv
  models/
  plots/
logs/
app.py
main.py
requirements.txt
setup.py
```
=======
# Household-power-consumption-ML
Household electricity consumption prediction using regression and classification algorithms.

