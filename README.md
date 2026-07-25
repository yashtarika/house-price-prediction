# 🏠 Indian House Price Prediction System

An end-to-end Machine Learning application designed to predict residential property prices across major Indian tech hub cities (Bengaluru, Mumbai, Delhi, Noida, Hyderabad, etc.) based on location and structural parameters.

---

## 📌 Project Overview

This project addresses real estate price estimation using Machine Learning. It processes tabular property features, applies One-Hot Encoding to categorical location variables within a Scikit-Learn Pipeline, and leverages an ensemble Random Forest Regressor to provide instant price estimations through an interactive Streamlit UI.

---

## 🛠️ Tech Stack & Libraries

- **Language:** Python 3.9+
- **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `ColumnTransformer`, `Pipeline`)
- **Data Manipulation:** Pandas, NumPy
- **User Interface:** Streamlit
- **Model Serialization:** Joblib

---

## 📂 Repository Structure

```text
house-price-prediction/
├── data/
│   └── housing_data.csv             # Multi-city real estate dataset
├── notebooks/
│   └── 01_eda_and_model_training.ipynb  # EDA, Data Preprocessing & Training
├── app.py                           # Streamlit Interactive Web Interface
├── house_price_model.pkl            # Trained ML Model Pipeline
├── requirements.txt                 # Project dependencies
└── README.md                        # Project documentation
```
