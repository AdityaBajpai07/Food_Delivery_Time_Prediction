# Food Delivery Time Prediction 🛵⏱️

An end-to-end machine learning project predicting food delivery times (`Time_taken(min)`) across 45,593 delivery orders using domain feature engineering, leakage-free preprocessing pipelines, and regression modeling.

## 📁 Project Structure
```text
Food_Delivery_Time_Prediction/
├── Data/
│   ├── train.csv                 # Raw dataset
│   └── Cleaned_Data.csv          # Cleaned & feature-engineered dataset (45,593 rows)
├── Notebook/
│   ├── 01_explore.ipynb          # Initial data inspection, missing value & anomaly cleaning
│   └── 02_eda_pipeline.ipynb     # Diagnostic EDA, ColumnTransformer pipeline & baseline model
├── .gitignore
└── README.md
```

## 📅 Weekly Progress Log
Week 1 (Completed):

Cleaned raw dataset (45,593 records) and engineered 4 domain features: Distance(KM) (Haversine formula), Prep_Time(Min), Order_Hour, and Order_DayOfWeek.

Conducted diagnostic EDA across traffic, weather, vehicle condition, and distance.

Built a leakage-free ColumnTransformer (StandardScaler, OrdinalEncoder, OneHotEncoder) generating 23 processed features.

Trained a Linear Regression baseline (MAE: ±4.83 min, RMSE: ±6.06 min, R²: 0.5806).

Week 2 (In Progress): Tree-based models (Random Forest, XGBoost), cross-validation, and error analysis.

Week 3 (Upcoming): Hyperparameter tuning and serialized Pipeline export.

Week 4 (Upcoming): Interactive Streamlit prediction app deployment.