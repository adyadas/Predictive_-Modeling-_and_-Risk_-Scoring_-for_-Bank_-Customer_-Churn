# Predictive Modeling and Risk Scoring for Bank Customer Churn

## Abstract
Customer churn can reduce customer lifetime value, revenue stability, and opportunities for cross-selling. This project develops a supervised machine-learning workflow to estimate the probability that a bank customer will exit. The supplied dataset contains 10,000 customer records and the binary target `Exited`. The workflow includes exploratory analysis, preprocessing, feature engineering, stratified model evaluation, probability scoring, explainability through permutation importance, and a Streamlit decision-support dashboard. Model performance must be reported from the generated test metrics rather than assumed in advance.

## 1. Introduction
Banks can use churn risk estimates to prioritize customer-service reviews and evaluate retention strategies. A model should support, not replace, human judgment. The project focuses on predicting the target `Exited` from customer attributes and engagement indicators.

## 2. Objectives
1. Estimate customer-level churn probabilities.
2. Compare interpretable and tree-based classifiers.
3. Evaluate precision, recall, F1 and ROC-AUC, not accuracy alone.
4. Identify features that contribute predictive information.
5. Demonstrate a dashboard with customer scoring and hypothetical scenarios.

## 3. Dataset and initial audit
The supplied CSV contains 10,000 rows and 14 columns: Year, CustomerId, Surname, CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary and Exited. Initial inspection found no missing values and no exact duplicate rows. `Exited` is the target. In this file, 2,037 records have `Exited=1` and 7,963 have `Exited=0`, giving a churn proportion of 20.37%. `Year` is constant at 2025 and is excluded. `CustomerId` and `Surname` are identifiers and are excluded from modeling.

## 4. Methodology
### 4.1 Preprocessing
A stratified 80/20 train-test split preserves the class distribution. Numerical columns are median-imputed and standardized in a scikit-learn pipeline. `Geography` and `Gender` are imputed with the most frequent value and one-hot encoded. The preprocessing pipeline is fitted only on training data to reduce leakage.

### 4.2 Feature engineering
The workflow creates:
- Balance-to-salary ratio: `Balance / (EstimatedSalary + 1)`.
- Product density: `NumOfProducts / (Tenure + 1)`.
- Engagement-product interaction: `IsActiveMember * NumOfProducts`.
- Age-tenure interaction: `Age * Tenure`.

These are candidate predictive features; their usefulness is assessed empirically.

### 4.3 Models
The model comparison includes Logistic Regression, Decision Tree, Random Forest and Gradient Boosting. The selected model is Gradient Boosting based on ROC-AUC in the supplied training script. The initial classification threshold is 0.35 to provide a different precision-recall balance from the default 0.50. The threshold should be tuned against business costs on validation data.

### 4.4 Evaluation
Report accuracy, precision, recall, F1-score, ROC-AUC and the confusion matrix. Precision measures the proportion of flagged customers who actually churned; recall measures the proportion of churners detected. ROC-AUC evaluates ranking ability across thresholds. Do not claim that one metric alone represents “high accuracy.”

## 5. Results
Run `python train_model.py`. Copy the exact values from `outputs/model_comparison.csv` and `outputs/selected_model_metrics.json` into this section. Include `outputs/confusion_matrix.png` and `outputs/feature_importance.png`. Results depend on the exact dataset and software versions; do not invent or manually alter metrics.

## 6. Explainability
Permutation importance measures the reduction in test ROC-AUC when a feature is shuffled. It is a model-level measure of predictive usefulness, not proof of causality. For a stronger extension, add SHAP explanations and partial dependence plots. Avoid interpreting sensitive or proxy attributes as causal drivers.

## 7. Streamlit application
The application provides:
1. Customer churn risk calculator.
2. Test-set probability distribution.
3. Model performance and permutation feature importance.
4. What-if simulator for engagement and product-count inputs.

## 8. Business recommendations
- Use risk bands to prioritize voluntary customer-service outreach, not to deny services.
- Validate any retention offer through controlled experiments.
- Monitor false positives and false negatives alongside campaign cost.
- Review subgroup performance across geography and gender.
- Recalibrate and retrain only after monitoring data quality and drift.

## 9. Limitations and responsible use
The dataset's provenance must be verified; its column structure alone does not establish that it was provided by the European Central Bank. Historical patterns may not persist. Predictions can be miscalibrated and may perform differently across customer groups. Customer data must be handled under applicable privacy and security requirements. Human review is required before customer-impacting action.

## 10. Conclusion
The project demonstrates an end-to-end churn prediction workflow and an interactive risk-scoring prototype. Its practical value depends on out-of-sample performance, threshold selection, fairness checks, calibration, and evidence that retention interventions improve outcomes.

## References
- scikit-learn documentation: https://scikit-learn.org/stable/
- Streamlit documentation: https://docs.streamlit.io/
- SHAP documentation (optional extension): https://shap.readthedocs.io/
