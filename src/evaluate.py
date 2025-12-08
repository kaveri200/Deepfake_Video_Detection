#!/usr/bin/env python3
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from src.data_pipeline import build_dataset
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "xception_final.h5"
TEST_CSV = ROOT / "data" / "test.csv"

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)
    return tf.keras.models.load_model(str(MODEL_PATH))

def main():
    model = load_model()
    test_ds, test_len = build_dataset(str(TEST_CSV), batch_size=32, img_size=(299,299), shuffle=False)
    y_true = []
    y_pred = []
    for x, y in test_ds:
        preds = model.predict(x).ravel()
        y_true.extend(y.numpy().tolist())
        y_pred.extend(preds.tolist())
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    print("AUC:", roc_auc)

    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend(loc='lower right')
    plt.savefig(str(ROOT / "checkpoints" / "roc_curve.png"))
    print("Saved ROC curve to checkpoints/roc_curve.png")

    preds_binary = (y_pred > 0.5).astype(int)
    print("Confusion matrix:\n", confusion_matrix(y_true, preds_binary))
    print("Classification report:\n", classification_report(y_true, preds_binary))

if __name__ == "__main__":
    main()
