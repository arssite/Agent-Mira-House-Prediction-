# 🏠 Agent Mira – House Price Prediction

This repository contains the solution for **Case Study 2: House Price Prediction** as part of the **Data Science assessment for Agent Mira**.
The project demonstrates an end-to-end machine learning workflow, from exploratory data analysis to model deployment via an API.

---

## 📌 Problem Statement

The objective is to build a machine learning model that predicts **house prices** based on property attributes such as size, location, condition, and age.
The solution should be accurate, interpretable, and deployable in a production-like environment.

---

## 📂 Repository Structure

```
Agent-Mira-House-Prediction/
│
├── api/
│   ├── main.py              # FastAPI application for inference
│   ├── requirements.txt     # API dependencies
│   └── Procfile             # Render deployment config
│
├── notebooks/
│   └── CaseStudy_House_Price_Prediction.ipynb
│                           # EDA, feature engineering, modeling
│
├── Case Study 1 Data.xlsx   # Provided dataset (reference)
├── Case Study 2 Data.xlsx   # House price prediction dataset
└── README.md
```

---

## 📊 Exploratory Data Analysis (EDA)

Key steps performed:

* Data inspection and schema validation
* Missing value analysis
* Target variable (`Price`) distribution
* Feature relationships with price
* Identification of data quality issues

Rows with missing target values were removed to ensure valid supervised learning.

---

## 🛠 Feature Engineering

* Created **Property Age** from `Year Built`
* Handled missing numerical values using median imputation
* Encoded categorical features using a preprocessing pipeline
* Standardized numerical features where required
* Prevented data leakage by separating features and target properly

---

## 🤖 Modeling Approach

### Baseline Model

* **Linear Regression**
* Used to establish a performance benchmark

### Advanced Model

* **Random Forest Regressor**
* Captures non-linear relationships
* Supports multicore training using `n_jobs = -1`

### Evaluation Metrics

* RMSE
* MAE
* R² Score

**Random Forest** achieved better performance and was selected for deployment.

---

## ⚡ Multicore Processing

The Random Forest model was trained using:

```python
n_jobs = -1
```

This enables parallel processing across CPU cores, improving training efficiency and scalability.

---

## 🚀 Model Deployment (API)

The trained model is deployed using **FastAPI**.

### Available Endpoints

#### `POST /predict`

Predicts the price for a single property.

Example request:

```json
{
  "Location": "CityA",
  "Size": 2500,
  "Bedrooms": 3,
  "Bathrooms": 2,
  "Year_Built": 2000,
  "Condition": "Good",
  "Type": "Single Family"
}
```

Example response:

```json
{
  "predicted_price": 587355
}
```

#### `POST /predict-batch`

Predicts prices for multiple properties in a single request.

---

## 🌐 Deployment

* Backend API deployed using **Render**
* Model loaded via `joblib`
* REST-based inference for easy integration

API details and usage are documented in the `api/` directory.

---

## 📈 Results & Learnings

* Random Forest effectively captured non-linear price drivers
* Proper preprocessing pipelines reduced runtime errors
* Deployment surfaced real-world issues (NaNs, schema validation)
* End-to-end pipeline closely mirrors production ML systems

---

## 🔮 Future Improvements

* Incorporate real-time market trends
* Add advanced models (XGBoost, CatBoost)
* Implement model monitoring & drift detection
* Improve feature richness (neighborhood, amenities)

---

## 👤 Author

**Anmol Ratan Srivastava**
🔗 GitHub: [https://github.com/arssite](https://github.com/arssite)

---

## 📎 Note

This repository is part of a technical assessment and is intended to demonstrate data science, machine learning, and deployment skills in a real-world context.
