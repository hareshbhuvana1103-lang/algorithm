"""Train the trained-vs-yoked SVM on all the data and save it.

Usage: python scripts/train.py
Reads raw/suppltable-1.csv, holds some animals back for predict.py, and saves the model.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent  # the folder above scripts/
DATA_FILE = ROOT / "raw" / "suppltable-1.csv"
OUT_DIR = ROOT / "output"
# Every other column is an input (the same ones svm.py uses)
DROP = ["ID", "Day", "treatment", "training", "trial", "trialNum", "ShockOnOff",
        "PairedPartner", "NumShock", "ShockPerEntrance"]


def prepare(df):
    df = df[df.trial != "Pre"].reset_index(drop=True)  # no training has happened yet
    for col in ["Speed1stEntr", "Speed2ndEntr"]:
        df[col] = df[col].replace(-1, np.nan)  # -1 marks "not applicable"
    return df


def train(df):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          SVC(class_weight="balanced"))
    grid = [
        {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1, 10]},
        {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100],
         "svc__gamma": ["scale", 0.01, 0.001]},
    ]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1)
    search = GridSearchCV(model, grid, cv=cv, scoring="balanced_accuracy")
    search.fit(df.drop(columns=DROP), df["training"], groups=df["ID"])
    print(f"Best settings: {search.best_params_}")
    return search.best_estimator_


if __name__ == "__main__":
    df = pd.read_csv(DATA_FILE)

    # Hold back about 20% of the animals; the model never sees them
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(splitter.split(df, df["training"], df["ID"]))

    OUT_DIR.mkdir(exist_ok=True)
    df.iloc[test_idx].to_csv(OUT_DIR / "test_data.csv", index=False)
    train_df = prepare(df.iloc[train_idx])
    joblib.dump(train(train_df), OUT_DIR / "svm_model.joblib")
    print(f"Trained on {train_df.ID.nunique()} animals; "
          f"{df.iloc[test_idx].ID.nunique()} held back. Files are in {OUT_DIR}")