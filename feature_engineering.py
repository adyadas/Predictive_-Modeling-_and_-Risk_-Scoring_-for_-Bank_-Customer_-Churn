import numpy as np
import pandas as pd

DROP_COLUMNS = ["CustomerId", "Surname", "Year"]

def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create the same engineered features during training and prediction."""
    X = data.copy()
    X = X.drop(columns=[c for c in DROP_COLUMNS if c in X.columns], errors="ignore")
    X["BalanceSalaryRatio"] = X["Balance"] / (X["EstimatedSalary"] + 1.0)
    X["ProductDensity"] = X["NumOfProducts"] / (X["Tenure"] + 1.0)
    X["EngagementProduct"] = X["IsActiveMember"] * X["NumOfProducts"]
    X["AgeTenure"] = X["Age"] * X["Tenure"]
    return X
