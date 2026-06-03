# 🚚 Food Delivery Duration Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Pandas](https://img.shields.io/badge/Pandas-2.0-green)
![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.3-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0-red)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Project Overview

This project builds a **Machine Learning model to predict food delivery duration** based on restaurant, weather, and order details. It is the second part of a two-project series on a synthetic food delivery dataset from Kaggle.

The project covers the complete ML workflow — from data cleaning and EDA to model training, evaluation, and deployment via a **Streamlit web app** where users can predict delivery time interactively.

🔗 **Related Project:** [EDA Project](https://github.com/Tushar068/EDA_on_Synthetic_Food_Delivery_Transactions)

---

## 📂 Dataset Information

| Property | Details |
|---|---|
| Source | Kaggle |
| Rows | 10,000 |
| Columns | 31 |
| Time Period | 2 Years |
| Cities | New York, Los Angeles, Chicago, Houston, Phoenix, San Antonio, San Diego, Philadelphia |

---

## 📁 Project Structure

```
food-delivery-ml/
 ┣ 📁 data/
 ┃  ┗ synthetic_food_delivery_transactions.csv
 ┣ 📁 Delivery Duration Prediction/
 ┃  ┣ app.py
 ┃  ┣ delivery_model.pkl
 ┃  ┗ model_columns.pkl
 ┣ 📁 notebooks/
 ┃  ┗ Food_Delivery_Duration_EDA_and_Prediction.ipynb
 ┣ 📁 visuals/
 ┃  ┣ 01_delivery_duration_distribution.png
 ┃  ┣ 02_avg_prep_time_distribution.png
 ┃  ┣ 03_order_count_time_of_day.png
 ┃  ┣ 04_delivery_duration_by_city.png
 ┃  ┣ 05_delivery_duration_time_of_day.png
 ┃  ┣ 06_precipitation_vs_delivery.png
 ┃  ┣ 07_correlation_heatmap.png
 ┃  ┗ 08_delivery_city_time_of_day.png
 ┗ 📄 README.md
```

---

## 🛠️ Libraries Used

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import streamlit as st
```

---

## 🔄 Project Workflow

```
Data Cleaning → Feature Engineering → Outlier Treatment →
EDA (8 Visuals) → Encoding → Train Test Split →
Model Training → Evaluation → Streamlit App
```

---

## 🧹 Data Cleaning

- Converted 3 date columns from `object` to `datetime`
- Converted 4 ID columns from `int64` to `str` — they are identifiers, not quantities
- Created `has_event` binary flag (0/1) from `event_flag` — null means no event occurred
- Filled `discount_code` and `discount_type` nulls with `'None'`
- Identified 775 cancelled orders via null `delivery_timestamp`
- Filtered to `df_delivered` — 9,225 completed orders only

---

## ⚙️ Feature Engineering

| New Column | Description |
|---|---|
| `order_hour` | Hour extracted from `order_timestamp` |
| `order_month` | Month name extracted from `order_timestamp` |
| `Time_of_Day` | Morning / Afternoon / Evening / Night based on hour |
| `has_event` | 1 if special event occurred, 0 otherwise |

---

## 📊 Outlier Treatment

Applied IQR method on the target column `delivery_duration_actual`:

| | Value |
|---|---|
| Lower Fence | 16.0 mins |
| Upper Fence | 80.0 mins |
| Outliers Found | 21 |

Outliers were **capped** instead of removed to retain all 9,225 rows:
```python
df_delivered['delivery_duration_actual'] = np.where(
    df_delivered['delivery_duration_actual'] > upper_fence, upper_fence,
    df_delivered['delivery_duration_actual'])
```

---

## 📈 EDA Visuals

8 visualizations covering univariate, bivariate and multivariate analysis:

| # | Type | Chart | Finding |
|---|---|---|---|
| 1 | Univariate | Distribution of Delivery Duration | Bell shaped, centered ~48 mins |
| 2 | Univariate | Distribution of Avg Prep Time | Most restaurants take 20-35 mins |
| 3 | Univariate | Order Count by Time of Day | Night has the most orders |
| 4 | Bivariate | Delivery Duration by City | Phoenix slowest, LA fastest |
| 5 | Bivariate | Delivery Duration by Time of Day | Similar across all time slots |
| 6 | Bivariate | Precipitation vs Delivery Duration | Slight positive relationship |
| 7 | Multivariate | Correlation Heatmap | Estimated duration is strongest predictor |
| 8 | Multivariate | Delivery Duration by City and Time of Day | Night orders slowest in most cities |

---

## 🤖 ML Model

**Target Column:** `delivery_duration_actual` (Regression Problem)

### Features Used

```python
features = [
    'restaurant_city',
    'restaurant_avg_prep_time',
    'weather_precipitation',
    'weather_temperature',
    'is_weekend',
    'has_event',
    'Time_of_Day',
    'delivery_duration_estimated'
]
```

### Preprocessing
- Converted `is_weekend` boolean to integer
- Applied **One Hot Encoding** on `restaurant_city` and `Time_of_Day` using `pd.get_dummies()` with `drop_first=True` to avoid multicollinearity
- **Train Test Split** — 75% training, 25% testing with `random_state=42`
- Applied **StandardScaler** on Linear Regression only — tree based models do not require scaling

### Models Trained

| Model | Notes |
|---|---|
| Linear Regression | Baseline model — trained on scaled data |
| Decision Tree Regressor | `max_depth=5` to prevent overfitting |
| Random Forest Regressor | `n_estimators=100`, ensemble of 100 trees |

---

## 📋 Results

| Model | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|
| **Decision Tree** | **5.11** | **35.61** | **5.97** | **0.73** |
| Random Forest | 5.30 | 39.22 | 6.26 | 0.70 |
| Linear Regression | 5.47 | 42.89 | 6.55 | 0.67 |

**Best Model — Decision Tree Regressor**
- R2 of **0.73** means the model explains **73% of the variation** in delivery time
- Average prediction error of **~5 minutes** which is acceptable for delivery time prediction
- Remaining 27% variation is likely due to factors not in the dataset — traffic, road conditions, delivery distance

---

## 🌐 Streamlit App

An interactive web app where users can predict delivery duration by filling in order details.

### Inputs
| Field | Type |
|---|---|
| Restaurant City | Dropdown |
| Time of Day | Dropdown |
| Restaurant Avg Preparation Time | Number input |
| Weather Precipitation | Number input |
| Weather Temperature | Number input |
| Estimated Delivery Duration | Number input |
| Weekend | Checkbox |
| Special Event | Checkbox |

### Output
After clicking **"Predict Delivery Duration"** the app displays the predicted delivery time in minutes.

### Run the App Locally
```bash
cd "Delivery Duration Prediction"
streamlit run app.py
```

---

## 💾 Saved Model Files

| File | Description |
|---|---|
| `delivery_model.pkl` | Trained Decision Tree model |
| `model_columns.pkl` | Feature columns used during training |

Saved using `joblib`:
```python
joblib.dump(dt, 'delivery_model.pkl')
joblib.dump(X.columns.tolist(), 'model_columns.pkl')
```

---

## ▶️ How to Run

1. Clone the repository
```bash
git clone https://github.com/your-username/food-delivery-ml.git
```

2. Install required libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

3. Run the Streamlit app
```bash
cd "Delivery Duration Prediction"
streamlit run app.py
```

---

## 🔗 Related Project

👉 [EDA on Synthetic Food Delivery Transactions](https://github.com/Tushar068/EDA_on_Synthetic_Food_Delivery_Transactions)
