# Food Delivery Time Prediction 🚴‍♂️🍔

An end-to-end machine learning project predicting food delivery times (`Time_taken(min)`) across 45,593 delivery orders using domain feature engineering, leakage-free preprocessing pipelines, and regression modeling.

## 📁 Project Structure
```text
Food_Delivery_Time_Prediction/
├── Data/
│   ├── train.csv                    # Raw dataset
│   └── Cleaned_Data.csv             # Cleaned & feature-engineered dataset (45,593 rows)
├── models/
│   └── lgbm_delivery_pipeline.joblib # Serialized tuned LightGBM + preprocessor pipeline
├── Notebook/
│   ├── 01_explore.ipynb             # Initial data inspection, missing value & anomaly cleaning
│   ├── 02_eda_pipeline.ipynb          # Diagnostic EDA, ColumnTransformer pipeline & baseline model
│   ├── 03_model_experiment.ipynb      # Model benchmarking, residual diagnostics & hyperparameter tuning
│   └── 04_shap_explainability.ipynb # SHAP global/local explainability, error audit & pruning
├── .gitignore
├── app.py                           # Interactive Streamlit inference app
├── README.md
└── requirements.txt                 # Pinned runtime dependencies for local & cloud deployment
```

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

**Week 3 (Completed):**
* Performed global & local **SHAP explainability** (beeswarm, bar, and waterfall plots) on the tuned LightGBM pipeline (`models/lgbm_delivery_pipeline.joblib`).
* Analyzed feature interactions via **SHAP dependence plots**, uncovering sharp non-linear threshold "cliffs" at the scaled mean (`0.0`) for both `Distance(KM)` and `delivery_person_Age`, with poor vehicle condition amplifying delays.
* Conducted a **worst-error audit** on top-5 misses (~17–25 min gaps). The #1 miss (Order #3961: actual `54 min` vs. predicted `28.97 min`) showed that a `Low` traffic tag pulled the prediction down by `-4.53 min`, pointing to unobserved real-world delays missing from the dataset.
* Ran a **feature pruning experiment** dropping the 11 weakest features (mean `|SHAP| < 0.25 min`). Pruning slightly worsened performance (MAE: `3.1441` → `3.1788 min` | RMSE: `3.9321` → `3.9786 min`), so the full **23-feature baseline pipeline** was retained.

**Week 4 (Completed):**
* Built and locally verified `app.py` with the 14-feature inference form and MAE-based expected range (`±3.14 min`).
* Pinned dependencies in `requirements.txt`, pushed updates to GitHub (`1df12c6`), made the repository public, and deployed the live app on Streamlit Community Cloud.
* [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fooddeliverytimeprediction-pvc7tsqzxeqkzgt85gclapp.streamlit.app)
