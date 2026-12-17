# Customer Churn Prediction App

## Project Overview

A machine learning application built with Python and Streamlit to estimate the probability of customer churn using tenure and billing information. The project demonstrates how a classification model can be integrated into an interactive interface to support customer retention analysis.

## 🚀 Live Application

[Launch Customer Churn Prediction App](https://churn-prediction-app-gyhqspl9ep3cmuqtggb9bk.streamlit.app)

## 📸 Application Preview

![Customer Churn Prediction App](Screenshot%202026-12-04%20125008.png)

## 📊 Sample Prediction

| Input / Output | Value |
| --- | --- |
| Customer tenure | 12 months |
| Monthly charges | ₹50 |
| Total charges | ₹7,000 |
| Predicted churn probability | 72.99% |
| Classification | Customer will churn |
| Risk level | High risk |

This is an illustrative application output, not a model accuracy score. The sample billing values are illustrative and have not been validated for consistency.

## Runtime verification — 17 Dec 2026

The hosted app accepted a synthetic customer with tenure 12 months, monthly charges ₹50 and total charges ₹600. Clicking Predict returned “Customer will stay” and displayed 54.66% probability, consistent with the documented 0.55 threshold. This is a functional smoke test, not validation of predictive accuracy.

## Customer behavior evidence

![Observed churn prevalence by contract type](churn_insights.png)

The original training-course dataset contains 7,043 customers (1,869 labelled churn, 5,174 not churn), with 11 missing/non-numeric TotalCharges entries. Month-to-month churn prevalence was 42.7%, versus 11.3% for one-year and 2.8% for two-year contracts. These are associations, not causal effects.

## Independent model benchmark

An independently rerun benchmark uses tenure, MonthlyCharges and TotalCharges, a stratified 80/20 split (1,409 hold-out rows), median imputation fitted on training data, scaling for logistic regression, and random seed 42. It **does not identify or replace the deployed model.pkl**.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.50 | 0.7722 | 0.6015 | 0.4198 | 0.4945 | 0.8104 |
| Logistic regression | 0.55 | 0.7850 | 0.6636 | 0.3850 | 0.4873 | 0.8104 |
| Random forest | 0.50 | 0.7537 | 0.5452 | 0.4358 | 0.4844 | 0.7587 |
| Random forest | 0.55 | 0.7559 | 0.5595 | 0.3770 | 0.4505 | 0.7587 |

The higher cutoff improves precision for logistic regression but misses more churners. Retention costs and validation should guide threshold selection. Reproduce with `pip install pandas matplotlib scikit-learn` then `python evaluate_baseline.py customer_churn.csv` using the original course dataset. See [benchmark code](evaluate_baseline.py).

## Business Objective

Identify customers who may be at risk of leaving so that retention teams can prioritize further investigation.

## Features

- Interactive inputs for customer tenure (months), monthly charges (₹), and total charges (₹).
- Churn probability displayed as a percentage.
- Churn or stay classification using a probability threshold of 0.55 (churn when probability exceeds 55%).
- High-risk warning when churn probability exceeds 70%.
- Customer input summary.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application logic |
| Streamlit | Interactive web interface |
| NumPy | Model input preparation |
| Scikit-learn | Machine learning dependency |
| Pickle | Loading the saved model |

## Project Workflow

Customer inputs → NumPy feature array → Saved classification model → Churn probability → Threshold-based prediction → Risk warning and results.

## Key Repository Files

```text
churn-prediction-app/
├── app.py             # Streamlit application
├── model.pkl          # Saved prediction model
├── requirements.txt  # Python dependencies
└── README.md          # Project documentation
```

## Installation and Usage

```bash
git clone https://github.com/maheshmk30061999-ai/churn-prediction-app.git
cd churn-prediction-app
pip install -r requirements.txt
streamlit run app.py
```

Enter the customer details and click **Predict** to view the estimated churn probability and classification. Load the pickle file only from a trusted source.

## Model Evaluation and Limitations

The application uses a saved model exposing `predict_proba`. The training dataset, algorithm identity and validation metrics are not established by the application source. The displayed probability is a model estimate, not a guarantee of customer behavior. Further validation is needed before business deployment.

## Future Improvements

- Document the training dataset, preprocessing and model selection.
- Report precision, recall, F1-score, ROC-AUC and confusion matrix on held-out data.
- Validate the decision threshold against business retention costs.
- Add batch prediction and monitoring.

## Author

Mahesh S — [GitHub](https://github.com/maheshmk30061999-ai)
