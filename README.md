# Credit Card Fraud Detection

An end-to-end machine learning project for detecting fraudulent credit card transactions on a highly imbalanced dataset. This project compares multiple classification models and evaluates them with fraud-focused metrics.

## Project Overview

Credit card fraud detection is a binary classification problem where fraudulent transactions are rare compared to legitimate ones. In this project, I built a full workflow to:

- Load and inspect real transaction data
- Handle class imbalance with SMOTE
- Train multiple machine learning models
- Compare models using Precision, Recall, F1-score, and ROC-AUC

## Dataset

- Source: Kaggle (mlg-ulb/creditcardfraud)
- File used: `creditcard.csv`
- Target column: `Class`
	- `0` = Not Fraud
	- `1` = Fraud

The dataset is strongly imbalanced, which makes fraud detection challenging and requires careful model evaluation.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- XGBoost
- Matplotlib, Seaborn

## Workflow

1. Install dependencies (`imbalanced-learn`, `xgboost`)
2. Download and extract dataset
3. Load data and inspect class distribution
4. Explore data with class count plot and correlation heatmap
5. Scale `Amount` and `Time`, then drop original columns
6. Split into train/test sets with stratification
7. Apply SMOTE on training data only
8. Train and evaluate:
	 - Logistic Regression
	 - Decision Tree
	 - Random Forest
	 - K-Nearest Neighbors
	 - XGBoost

## Model Results

Fraud-class performance summary from the notebook:

| Model | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.06 | 0.92 | 0.11 | 0.9698 |
| Decision Tree | 0.37 | 0.78 | 0.50 | 0.8866 |
| Random Forest | 0.84 | 0.83 | 0.84 | 0.9788 |
| K-Nearest Neighbors | 0.46 | 0.88 | 0.61 | 0.9536 |
| XGBoost | 0.73 | 0.89 | 0.80 | 0.9792 |

## Key Findings

- XGBoost achieved the highest ROC-AUC (`0.9792`) with a strong precision/recall balance.
- Random Forest delivered the best fraud F1-score (`0.84`) and very strong precision (`0.84`).
- Logistic Regression captured most fraud cases (high recall) but produced many false positives (very low precision).

Overall, XGBoost was selected as the best model in this notebook due to its top ranking on ROC-AUC and robust fraud-class performance.

## Repository Structure

```text
Credit-Card-Fraud-Detection/
	Credit_Card_Fraud_Detection-2.ipynb
	README.md
```

## How to Run

1. Open `Credit_Card_Fraud_Detection-2.ipynb` in Jupyter or Google Colab.
2. Install dependencies:
	 ```bash
	 pip install imbalanced-learn xgboost
	 ```
3. Ensure the dataset is downloaded and extracted so `creditcard.csv` is available.
4. Run all notebook cells in order.

## Future Improvements

- Add threshold tuning for precision-recall tradeoff
- Perform cross-validation for more robust comparison
- Add model explainability (SHAP/feature importance)
- Package the best model as a simple API for real-time scoring

## Author

Mohammed Akram

