# Predictive Modeling and Risk Scoring for Bank Customer Churn

## Project overview
This project predicts the probability that a bank customer will exit (`Exited=1`) and provides an interactive Streamlit dashboard.

## Dataset
Place `European_Bank.csv` in `data/`. The supplied dataset has 10,000 rows and 14 columns. The target is `Exited`.

## Run the included trained model (Windows)
The ZIP already contains the trained pipeline at `models/best_model.pkl` and the evaluation outputs in `outputs/`. **You do not need to train the model first** to run the dashboard. Use Python 3.11 or newer (the included pickle was created with scikit-learn 1.8.0).

1. Open this project folder in VS Code.
2. Open Terminal and run:
2. Open this project folder in VS Code.
3. Open Terminal and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. Launch the dashboard:

```bash
streamlit run app.py
```

## Setup (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Optional: retrain the model
If you want to train again using the included dataset, run `python train_model.py`. It updates the model and evaluation files. The already-trained model is included, so this step is optional.

## Methodology
- Remove identifier fields (`CustomerId`, `Surname`) and constant `Year`.
- Add engineered ratios/interactions.
- Stratified 80/20 train-test split with fixed random seed.
- One-hot encode `Geography` and `Gender`; impute and scale numeric columns.
- Compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.
- Save a Gradient Boosting model and probability threshold of 0.35 as an initial recall/precision trade-off.
- Evaluate accuracy, precision, recall, F1, ROC-AUC, confusion matrix and permutation importance.

## Outputs
Training creates:
- `models/best_model.pkl`
- `outputs/model_comparison.csv`
- `outputs/selected_model_metrics.json`
- `outputs/test_predictions.csv`
- `outputs/feature_importance.csv`
- `outputs/feature_importance.png`
- `outputs/confusion_matrix.png`

## Important limitations
This is an educational prototype, not a production banking decision system. The dataset is historical and synthetic/benchmark-style in structure; confirm its provenance before describing it as real European Central Bank data. A churn probability is not a causal explanation. Review model fairness, calibration, data protection, security, drift, and human oversight before deployment. The threshold must be selected using business costs and validation data.
