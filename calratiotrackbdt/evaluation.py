from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import confusion_matrix, roc_auc_score

from .train.training import FEATURES, LABEL


def evaluate(data: Path, model_path: Path, threshold: float) -> dict:
    tracks = pd.read_parquet(data, columns=FEATURES + [LABEL])
    truth = tracks[LABEL]
    if set(truth.unique()) != {0, 1}:
        raise ValueError("ROC AUC requires labeled tracks from both classes (0 and 1)")
    model = xgb.Booster()
    model.load_model(model_path)
    scores = model.predict(xgb.DMatrix(tracks[FEATURES]))
    tn, fp, fn, tp = confusion_matrix(truth, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "tracks": len(tracks), "roc_auc": float(roc_auc_score(truth, scores)),
        "threshold": threshold, "true_pileup": int(tp), "false_pileup": int(fp),
        "true_nonpileup": int(tn), "false_nonpileup": int(fn),
    }
