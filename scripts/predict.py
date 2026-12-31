"""Predict trained vs yoked with the saved model.

Usage: python scripts/predict.py                 (the animals train.py held back)
       python scripts/predict.py raw/new.csv     (your own file, same columns)
"""
import sys
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from svm import OUT_DIR, prepare

path = sys.argv[1] if len(sys.argv) > 1 else OUT_DIR /"test_data.csv"
model = joblib.load(OUT_DIR / "svm_model.joblib")  # created by train.py
df = prepare(pd.read_csv(path))
df["prediction"] = model.predict(df[model.feature_names_in_])
df[["ID", "trial", "prediction"]].to_csv(OUT_DIR / "predictions.csv", index=False)
print(f"Predictions saved to {OUT_DIR / 'predictions.csv'}")

if "training" in df:  # true labels are available, so score the predictions
    print(f"Accuracy: {accuracy_score(df.training, df.prediction):.3f}")
    print(confusion_matrix(df.training, df.prediction, labels=["trained", "yoked"]))