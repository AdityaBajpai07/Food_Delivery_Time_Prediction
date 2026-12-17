# Food Delivery Time Prediction 🛵⏱️

An end-to-end machine learning project predicting food delivery times (`Time_taken(min)`) across 45,593 delivery orders using domain feature engineering, leakage-free preprocessing pipelines, and regression modeling.

## 📁 Project Structure
```text
Food_Delivery_Time_Prediction/
├── Data/
│   ├── train.csv                       # Raw dataset
│   └── Cleaned_Data.csv                # Cleaned & feature-engineered dataset (45,593 rows)
├── models/
│   └── lgbm_delivery_pipeline.joblib   # Serialized tuned LightGBM + preprocessor pipeline
├── Notebook/
│   ├── 01_explore.ipynb                # Initial data inspection, missing value & anomaly cleaning
│   ├── 02_eda_pipeline.ipynb           # Diagnostic EDA, ColumnTransformer pipeline & baseline model
│   └── 03_model_experiment.ipynb       # Model benchmarking, residual diagnostics & hyperparameter tuning
├── .gitignore
└── README.md

## 📅 Weekly Progress Log

**Week 1 (Completed):**
* Cleaned raw dataset (45,593 records) and engineered 4 domain features: `Distance(KM)` (Haversine formula), `Prep_Time(Min)`, `Order_Hour`, and `Order_DayOfWeek`.
* Conducted diagnostic EDA across traffic, weather, vehicle condition, and distance.
* Built a leakage-free `ColumnTransformer` (`StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`) generating 23 processed features.
* Trained a Linear Regression baseline (MAE: `±4.83 min`, RMSE: `±6.06 min`, R²: `0.5806`).

**Week 2 (Completed):**
* Benchmarked 4 regression models using leakage-free 5-fold cross-validation (`Linear Regression`, `Random Forest`, `XGBoost`, and `LightGBM`), with LightGBM achieving the strongest baseline 5-fold CV R² (`0.8229`).
* Performed residual diagnostics and top-5 worst error inspection, confirming zero-centered normal error distribution and identifying noisy ground-truth records.
* Tuned LightGBM via `RandomizedSearchCV` (20 iterations, 5-fold CV), improving Test performance to **MAE: `±3.14 min`**, **RMSE: `±3.93 min`**, and **R²: `0.8237`** (5-fold CV R²: `0.8248`).
* Exported the complete production-ready preprocessing + model pipeline via `joblib` (`models/lgbm_delivery_pipeline.joblib`).

**Week 3 (Upcoming):** Model explainability (SHAP global & local feature importance) and edge-case validation.

**Week 4 (Upcoming):** Interactive Streamlit prediction app deployment.