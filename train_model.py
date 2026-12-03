from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.inspection import permutation_importance

from feature_engineering import add_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "European_Bank.csv"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
if "Exited" not in df.columns:
    raise ValueError("Dataset must contain the target column 'Exited'.")

y = df["Exited"].astype(int)
X = add_features(df.drop(columns=["Exited"]))

categorical = ["Geography", "Gender"]
numeric = [c for c in X.columns if c not in categorical]

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

candidates = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=20, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=400, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

rows = []
fitted = {}
for name, estimator in candidates.items():
    pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipe.fit(X_train, y_train)
    probabilities = pipe.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probabilities)
    })
    fitted[name] = pipe

comparison = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False)
comparison.to_csv(OUT_DIR / "model_comparison.csv", index=False)

# Select Gradient Boosting based on ROC-AUC in this project setup.
# Threshold 0.35 is a practical starting point to balance precision and recall;
# the bank should choose its operating threshold using campaign costs.
best_name = "Gradient Boosting"
best_model = fitted[best_name]
threshold = 0.35
test_prob = best_model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= threshold).astype(int)

joblib.dump({
    "pipeline": best_model,
    "threshold": threshold,
    "model_name": best_name,
    "feature_columns": list(X.columns)
}, MODEL_DIR / "best_model.pkl")

final_metrics = {
    "model": best_name,
    "threshold": threshold,
    "accuracy": float(accuracy_score(y_test, test_pred)),
    "precision": float(precision_score(y_test, test_pred, zero_division=0)),
    "recall": float(recall_score(y_test, test_pred, zero_division=0)),
    "f1": float(f1_score(y_test, test_pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, test_prob)),
    "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
    "test_customers": int(len(y_test)),
    "churn_rate_full_dataset": float(y.mean())
}
with open(OUT_DIR / "selected_model_metrics.json", "w") as f:
    json.dump(final_metrics, f, indent=2)

pd.DataFrame({
    "actual_churn": y_test.to_numpy(),
    "churn_probability": test_prob,
    "predicted_churn": test_pred
}).to_csv(OUT_DIR / "test_predictions.csv", index=False)

# Permutation importance on original engineered input columns
perm = permutation_importance(
    best_model, X_test, y_test, n_repeats=8,
    random_state=42, scoring="roc_auc", n_jobs=-1
)
importance = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": perm.importances_mean
}).sort_values("Importance", ascending=False)
importance.to_csv(OUT_DIR / "feature_importance.csv", index=False)

plt.figure(figsize=(9, 6))
top = importance.head(12).sort_values("Importance")
plt.barh(top["Feature"], top["Importance"])
plt.xlabel("Mean decrease in ROC-AUC when feature is shuffled")
plt.title("Permutation Feature Importance")
plt.tight_layout()
plt.savefig(OUT_DIR / "feature_importance.png", dpi=160)
plt.close()

cm = confusion_matrix(y_test, test_pred)
plt.figure(figsize=(5, 4))
plt.imshow(cm)
plt.title(f"Confusion Matrix — {best_name} (threshold={threshold})")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.xticks([0, 1], ["Retained", "Churned"])
plt.yticks([0, 1], ["Retained", "Churned"])
for (i, j), value in np.ndenumerate(cm):
    plt.text(j, i, str(value), ha="center", va="center")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=160)
plt.close()

print("\\nModel comparison:")
print(comparison.to_string(index=False))
print("\\nSelected model metrics:")
print(json.dumps(final_metrics, indent=2))
print("\\nSaved model to models/best_model.pkl")
