# Executive Summary
## Predictive Modeling and Risk Scoring for Bank Customer Churn

### Purpose
The project develops a machine-learning prototype that estimates the likelihood that a bank customer will leave. The intended use is to help teams prioritize customer engagement and evaluate retention strategies.

### Dataset snapshot
- 10,000 customer records
- 14 original columns
- 2,037 churned customers (20.37%)
- 7,963 retained customers (79.63%)
- No missing values or exact duplicate rows detected in the supplied CSV

### Approach
The workflow removes identifiers and a constant year field, creates four derived features, uses a stratified train-test split, and compares Logistic Regression, Decision Tree, Random Forest and Gradient Boosting. It reports accuracy, precision, recall, F1 and ROC-AUC. A Streamlit app presents customer risk estimates, portfolio probability distributions, feature importance and hypothetical scenarios.

### How stakeholders should use the output
Use model scores as prioritization signals for human-reviewed customer outreach. Select a threshold based on the cost of missed churners versus unnecessary outreach. Evaluate retention campaigns with controlled experiments rather than assuming that a model score or feature association identifies a cause.

### Governance and limitations
Verify dataset provenance before attributing it to any institution. Assess calibration, fairness across relevant groups, privacy, security, drift and model stability. Do not use this educational prototype as the sole basis for decisions that affect access to banking products or services.

### Results
Insert the exact metrics generated in `outputs/selected_model_metrics.json` and compare models using `outputs/model_comparison.csv` after running `python train_model.py`.
