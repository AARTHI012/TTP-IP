"""
model_service.py
------------------
Loads the trained RUL and anomaly models and exposes simple scoring
functions the API layer calls. This is the seam where trained ML meets
the rest of the system — keep this the only place that touches model
internals so upgrading models later (new features, retrained weights,
a different algorithm) never requires touching app.py.
"""

import os
import joblib
import numpy as np
import pandas as pd
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "..", "models")

RUL_BUNDLE = joblib.load(os.path.join(MODELS_DIR, "rul_model.pkl"))
ANOMALY_BUNDLE = joblib.load(os.path.join(MODELS_DIR, "anomaly_model.pkl"))

RUL_MODEL = RUL_BUNDLE["model"]
RUL_FEATURES = RUL_BUNDLE["features"]
RUL_CAP = RUL_BUNDLE["rul_cap"]

ANOMALY_MODEL = ANOMALY_BUNDLE["model"]
ANOMALY_SCALER = ANOMALY_BUNDLE["scaler"]
ANOMALY_FEATURES = ANOMALY_BUNDLE["features"]

# rolling window of recent anomaly scores, used to smooth the live signal
_score_window = deque(maxlen=20)

# Equipment other than the turbine don't have dedicated trained models in
# this prototype (see README "scope" section) — they use a transparent
# heuristic derived directly from the simulator's accumulated wear state.
# This is intentionally simple and clearly labeled as such to judges.
HEURISTIC_RUL_DAYS_MAX = {
    "boiler": 520, "genr": 610, "pump": 250, "transformer": 700, "condenser": 480,
}


def score_turbine(reading: dict) -> dict:
    """Returns real RUL (cycles) and anomaly score for the turbine from
    trained models, given one live sensor reading."""
    row = pd.DataFrame([{f: reading[f] for f in RUL_FEATURES}])
    rul_pred = float(RUL_MODEL.predict(row)[0])
    rul_pred = float(np.clip(rul_pred, 0, RUL_CAP))

    anomaly_row = pd.DataFrame([{f: reading[f] for f in ANOMALY_FEATURES}])
    X = ANOMALY_SCALER.transform(anomaly_row)
    raw_score = float(-ANOMALY_MODEL.score_samples(X)[0])  # higher = more abnormal
    _score_window.append(raw_score)
    smoothed = float(np.mean(_score_window))

    is_outlier = ANOMALY_MODEL.predict(X)[0] == -1

    # map model outputs to a 0-100 "health" number for the UI
    # anomaly score typically ranges ~0.3 (very normal) to ~0.9+ (abnormal)
    health = float(np.clip(100 - (smoothed - 0.35) / 0.5 * 100, 5, 100))

    return {
        "health": round(health, 1),
        "rul_days": int(rul_pred * 3),  # convert model cycles -> approx days for display
        "anomaly_score": round(smoothed, 3),
        "is_outlier": bool(is_outlier),
    }


def score_heuristic_equipment(name: str, wear_fraction: float) -> dict:
    health = float(np.clip(100 - wear_fraction * 100, 5, 100))
    rul_days = int(HEURISTIC_RUL_DAYS_MAX[name] * (health / 100))
    return {"health": round(health, 1), "rul_days": rul_days}
