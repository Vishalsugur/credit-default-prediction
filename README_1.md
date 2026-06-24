# Credit Default Prediction 💳

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Best%20Model-green.svg)](https://xgboost.readthedocs.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

> **Course:** Application of Data Science in Finance (AI5247)  
> **Institution:** Hochschule Fulda — University of Applied Sciences, Germany  
> **Authors:** Sakshi Baburao Bhor | Vishal Sugur  
> **Date:** September 2025

---

## 📌 Project Overview

This project builds and compares **4 machine learning models** to predict whether a credit card client will **default on their next payment**, using the UCI/Kaggle *Default of Credit Card Clients* dataset (30,000 Taiwanese credit card clients, 2005).

The goal is to help financial institutions **identify high-risk clients early** to reduce credit losses — aligned with **Basel II/III regulatory requirements**.

---

## 📊 Dataset

| Property | Details |
|----------|---------|
| Source | UCI Machine Learning Repository / Kaggle |
| Records | 30,000 credit card clients |
| Features | 23 (demographics + payment history + bill amounts) |
| Target | `default.payment.next.month` (1 = default, 0 = no default) |
| Class Imbalance | ~22% defaulters vs 78% non-defaulters |

**Key Features:**
- `LIMIT_BAL` — Credit limit
- `PAY_0` to `PAY_6` — Repayment status (last 6 months) ← strongest predictors
- `BILL_AMT1` to `BILL_AMT6` — Bill statement amounts
- `PAY_AMT1` to `PAY_AMT6` — Previous payment amounts
- Demographics: `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`

---

## 🤖 Models & Results

| Model | Accuracy | AUC | Type I Error | Type II Error |
|-------|----------|-----|-------------|--------------|
| **XGBoost** ⭐ | **82.9%** | **0.83** | 6.1% | 63.6% |
| Random Forest | 82.6% | 0.75 | 5.9% | 64.2% |
| SVM (RBF Kernel) | 82.4% | 0.72 | 4.8% | 66.1% |
| Logistic Regression | 81.5% | 0.77 | 3.1% | 76.0% |

**✅ XGBoost selected as the best model** — highest accuracy, highest AUC, and lowest Type II error (missed defaulters), which is the most critical metric in credit risk management.

---

## 🔍 Key Findings

- **PAY_0 to PAY_6** (repayment status variables) are the **strongest predictors** of default
- **LIMIT_BAL** has a small negative correlation with default — higher credit limits = slightly lower risk
- **Demographic features** (age, gender, education) have very weak predictive power alone
- **Class imbalance** (22% defaulters) was handled via `scale_pos_weight` in XGBoost and stratified splitting
- **Threshold sensitivity analysis** at 80–95% showed XGBoost maintains the highest accuracy across all thresholds

---

## 📁 Project Structure

```
credit-default-prediction/
│
├── credit_default_prediction.ipynb   # Main notebook (12 sections)
├── UCI_Credit_Card.csv               # Raw dataset
├── UCI_Credit_Card_Clean.csv         # Cleaned dataset (generated)
└── README.md                         # Project documentation
```

---

## 🚀 How to Run

### Option 1 — Run on Google Colab
Click the badge below to open directly in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xKlxRC2ej3w8Q_2piKbKC7X7LjF_gb9s)

### Option 2 — Run Locally
```bash
# Clone the repository
git clone https://github.com/Vishalsugur/credit-default-prediction.git
cd credit-default-prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter

# Launch notebook
jupyter notebook credit_default_prediction.ipynb
```

---

## 📦 Dependencies

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
jupyter
```

---

## 📈 Notebook Structure

| Section | Description |
|---------|-------------|
| 1 | Imports & Data Loading |
| 2 | Data Overview & Cleaning |
| 3 | Exploratory Data Analysis (EDA) |
| 4 | Feature Engineering & Train-Test Split |
| 5 | Logistic Regression (Baseline) |
| 6 | Random Forest |
| 7 | XGBoost ⭐ |
| 8 | Support Vector Machine (SVM) |
| 9 | Threshold Sensitivity Analysis |
| 10 | ROC Curve Comparison |
| 11 | Final Model Comparison Table |
| 12 | Conclusion & Real-World Application |

---

## 💡 Real-World Application

This model can help banks and financial institutions:
- 🔴 Flag high-risk clients **before** they miss payments
- 📉 Reduce credit losses by adjusting credit limits for risky clients
- 📋 Meet **Basel II/III** regulatory requirements for credit risk assessment
- 🏦 Integrate into fintech loan approval and credit scoring platforms

---

## 📄 License

This project is for academic purposes — Hochschule Fulda, Data Science Department.
