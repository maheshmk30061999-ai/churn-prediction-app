# Customer Churn Prediction App

## Project Overview

A machine learning application built with Python and Streamlit to estimate the probability of customer churn using tenure and billing information. The project demonstrates how a classification model can be integrated into an interactive interface to support customer retention analysis.

## 🚀 Live Application

[Launch Customer Churn Prediction App](https://churn-prediction-app-gyhqspl9ep3cmuqtggb9bk.streamlit.app)

## 📸 Application Preview

<!-- Upload churn_prediction_output.webp to the repository root, then uncomment the following line to display the screenshot.
![Customer Churn Prediction App](churn_prediction_output.webp)
-->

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
