# Credit Card Fraud Detection

This project builds an ensemble fraud detection model using XGBoost and Random Forest on the `card_transdata.csv` dataset. It handles class imbalance with SMOTE and evaluates performance with confusion matrix, classification report, and ROC-AUC.

## Features

- Exploratory Data Analysis (EDA): distributions, categorical relationships, correlation heatmap.
- Data Cleaning: missing value imputation (median for numeric, most frequent for categorical).
- Scaling: robust scaling of skewed numeric features.
- Imbalance Handling: SMOTE synthetic minority oversampling.
- Hyperparameter Tuning: `RandomizedSearchCV` for XGBoost.
- Ensemble Modeling: Soft-voting between tuned XGBoost and Random Forest.
- Evaluation: F1, ROC-AUC, confusion matrix, ROC curve.

## Project Structure

```
credit_card_fraud_detection/
├── card_transdata.csv
├── creditCardFraudDetection.ipynb
├── requirements.txt
└── README.md
```

## Installation

```bash
# (Optional) create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

## Usage

Run the Jupyter notebook:

```bash
jupyter notebook creditCardFraudDetection.ipynb
```

Execute cells sequentially. Ensure `card_transdata.csv` is in the same directory.

## Key Columns

- distance_from_home
- distance_from_last_transaction
- ratio_to_median_purchase_price
- repeat_retailer
- used_chip
- used_pin_number
- online_order
- fraud (target)

## Model Workflow

1. Load data
2. EDA
3. Split train/test with stratification
4. Impute missing values
5. Scale numeric features
6. Apply SMOTE on training set
7. Tune XGBoost via randomized search (optimize F1)
8. Build voting ensemble with Random Forest
9. Evaluate on test set

## Extending

- Add feature importance plots (`best_xgb.feature_importances_`).
- Persist models with `joblib.dump(best_xgb, 'xgb_model.joblib')`.
- Implement threshold tuning for maximizing recall or precision.

## License

MIT

## Authors

Om Singhal
