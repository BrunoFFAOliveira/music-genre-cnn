"""Segment and recording classification metrics from complete probabilities."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, log_loss)
def classification_metrics(y, probabilities, num_classes=10):
    labels = np.arange(num_classes)
    y = np.asarray(y, dtype=np.int32)
    probabilities = np.asarray(probabilities)
    assert probabilities.shape == (len(y), num_classes)
    assert np.isfinite(probabilities).all() and np.all(probabilities >= 0)
    assert np.allclose(probabilities.sum(1), 1, atol=1e-5)
    predictions = probabilities.argmax(axis=1)
    cm = confusion_matrix(y, predictions, labels=labels)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    assert np.all(tn + fp > 0) and np.array_equal(np.unique(y), labels)
    return {"loss": float(log_loss(y, probabilities, labels=labels)),
            "accuracy": float(accuracy_score(y, predictions)),
            "macro_precision": float(precision_score(y, predictions, labels=labels, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y, predictions, labels=labels, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y, predictions, labels=labels, average="macro", zero_division=0)),
            "macro_specificity": float(np.mean(tn/(tn+fp))),
            "macro_roc_auc_ovr": float(roc_auc_score(y, probabilities, labels=labels, multi_class="ovr", average="macro"))}

def prediction_tables(metadata, targets, indices, probabilities, num_classes=10):
    prob_columns = [f"prob_{i}" for i in range(num_classes)]
    meta = metadata.iloc[indices][["feature_index", "recording_id", "class_id"]].reset_index(drop=True)
    assert np.array_equal(meta.feature_index.to_numpy(), indices)
    assert np.array_equal(meta.class_id.to_numpy(), targets[indices])
    segments = pd.concat([meta, pd.DataFrame(probabilities, columns=prob_columns)], axis=1)
    assert segments.groupby("recording_id").class_id.nunique().eq(1).all()
    recordings = segments.groupby("recording_id", sort=True).agg(
        {"class_id": "first", **{p: "mean" for p in prob_columns}}).reset_index()
    scores = {}
    for level, table in [("segment", segments), ("recording", recordings)]:
        for k, v in classification_metrics(table.class_id, table[prob_columns].to_numpy(), num_classes).items():
            scores[f"{level}_{k}"] = v
    return segments, recordings, scores
