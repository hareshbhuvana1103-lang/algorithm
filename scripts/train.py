"""SVM: classify trained vs yoked animals from place-avoidance behaviour.

Usage: python svm.py suppltable-1.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Labels, identifiers, design variables and shock counts are not used as inputs
DROP = ["ID", "Day", "treatment", "training", "trial", "trialNum", "ShockOnOff",
        "PairedPartner", "NumShock", "ShockPerEntrance"]


def main(path):
    df = pd.read_csv(path)
    df = df[df.trial != "Pre"].reset_index(drop=True)  # no training has happened yet

    X = df.drop(columns=DROP)
    for col in ["Speed1stEntr", "Speed2ndEntr"]:
        X[col] = X[col].replace(-1, np.nan)  # -1 marks "not applicable"
    y = df["training"]
    groups = df["ID"]  # all trials of one animal stay in the same fold

    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          SVC(class_weight="balanced"))
    grid = [
        {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1, 10]},
        {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100],
         "svc__gamma": ["scale", 0.01, 0.001]},
    ]

    # Nested cross-validation: the inner loop tunes, the outer loop tests
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1)
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=2)
    pred = np.empty(len(y), dtype=object)
    for fold, (tr, te) in enumerate(outer.split(X, y, groups), 1):
        search = GridSearchCV(model, grid, cv=inner, scoring="balanced_accuracy")
        search.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
        pred[te] = search.predict(X.iloc[te])
        print(f"Fold {fold}: accuracy {accuracy_score(y.iloc[te], pred[te]):.3f}  "
              f"{search.best_params_}")

    print(f"\nAccuracy:          {accuracy_score(y, pred):.3f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y, pred):.3f}")
    labels = ["trained", "yoked"]
    print(pd.DataFrame(confusion_matrix(y, pred, labels=labels),
                       index=[f"true {c}" for c in labels],
                       columns=[f"pred {c}" for c in labels]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "suppltable-1.csv")
