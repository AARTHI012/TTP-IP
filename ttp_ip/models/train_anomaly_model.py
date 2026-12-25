"""
train_anomaly_model.py
------------------------
Trains an Isolation Forest to flag abnormal sensor states. Unlike the RUL
model (which needs failure examples), anomaly detection is trained mostly
on NORMAL operation — the model learns what "healthy" looks like in
multivariate sensor space, then flags anything that falls outside that
learned envelope, without needing a labeled fault catalogue.

Training data: only cycles where fractional life < 0.5 (i.e. the first
half of each unit's life, well before meaningful wear) are used as the
"normal" reference distribution. This mirrors real practice: you train
the healthy baseline from early-life data, then score all incoming data
against it.
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "data", "turbine_run_to_failure.csv")

FEATURES = ["turbine_vibration_mms", "bearing_temp_c", "boiler_temp_c", "steam_pressure_bar"]


def main():
    df = pd.read_csv(DATA_PATH)
    df["frac_life"] = df.groupby("unit_id")["cycle"].transform(lambda c: c / c.max())
    normal = df[df["frac_life"] < 0.5]

    scaler = StandardScaler().fit(normal[FEATURES])
    X_normal = scaler.transform(normal[FEATURES])

    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,   # expect ~2% of even "normal" data to be borderline
        random_state=7,
    )
    model.fit(X_normal)

    # sanity check: score the full dataset and confirm anomaly rate rises
    # with fractional life (i.e. the model actually learned wear-related
    # abnormality, not just noise)
    X_all = scaler.transform(df[FEATURES])
    df["anomaly_score"] = -model.score_samples(X_all)  # higher = more abnormal
    bucket_means = df.groupby(pd.cut(df["frac_life"], 5))["anomaly_score"].mean()
    print("Mean anomaly score by life-fraction bucket (should increase left->right):")
    print(bucket_means.to_string())

    out_path = os.path.join(HERE, "anomaly_model.pkl")
    joblib.dump({"model": model, "scaler": scaler, "features": FEATURES}, out_path)
    print(f"\nSaved model -> {out_path}")


if __name__ == "__main__":
    main()
