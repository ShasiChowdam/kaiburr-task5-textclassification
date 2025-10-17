# src/evaluate_model.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")

# Must match your Task spec mapping used earlier
LABEL_NAMES = {
    0: "Credit reporting, repair, or other",
    1: "Debt collection",
    2: "Consumer Loan",
    3: "Mortgage",
}

def find_best_model_path(out_dir: str) -> str:
    """Pick the best_model_*.joblib saved in Step 3."""
    for name in os.listdir(out_dir):
        if name.startswith("best_model_") and name.endswith(".joblib"):
            return os.path.join(out_dir, name)
    raise FileNotFoundError("best model not found. run: python -m src.train_model")

def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: str):
    plt.figure(figsize=(6,5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=20, ha="right")
    plt.yticks(tick_marks, labels)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    # Load data
    X_train, X_test, y_train, y_test = joblib.load(os.path.join(OUT_DIR, "tfidf_data.joblib"))

    # Load best model
    best_path = find_best_model_path(OUT_DIR)
    clf = joblib.load(best_path)

    # Predict
    y_pred = clf.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    f1_w = f1_score(y_test, y_pred, average="weighted")
    f1_macro = f1_score(y_test, y_pred, average="macro")

    # ... keep earlier code ...

    # Confusion matrix (already OK)
    labels_sorted = sorted(LABEL_NAMES.keys())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    cm_path = os.path.join(OUT_DIR, "04_confusion_matrix.png")
    plot_confusion_matrix(cm, [LABEL_NAMES[i] for i in labels_sorted], cm_path)

    # Classification report (force the full label set)
    report_text = classification_report(
        y_test,
        y_pred,
        labels=labels_sorted,  # <-- important: ensures 4 classes are used, even if one is absent in y_test
        target_names=[LABEL_NAMES[i] for i in labels_sorted],
        zero_division=0
    )
    report_path = os.path.join(OUT_DIR, "05_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"F1 (weighted): {f1_w:.4f}\n")
        f.write(f"F1 (macro): {f1_macro:.4f}\n\n")
        f.write(report_text)

    # ... keep the rest ...

    # Also save a compact CSV with per-class metrics
    lines = [l for l in report_text.splitlines() if l.strip()]
    rows = []
    for line in lines:
        parts = line.split()
        # try to parse rows that look like: "<label words>  precision recall f1-support"
        if len(parts) >= 5 and parts[0] not in ("precision","accuracy","macro","weighted"):
            # label name can have spaces; metrics are the last 4 tokens
            *label_tokens, prec, rec, f1s, supp = parts
            label_name = " ".join(label_tokens)
            try:
                rows.append({
                    "label": label_name,
                    "precision": float(prec),
                    "recall": float(rec),
                    "f1": float(f1s),
                    "support": int(float(supp)),
                })
            except:
                pass
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "06_per_class_metrics.csv"), index=False)

    print("✅ Evaluation done")
    print(f"- Accuracy: {acc:.4f} | F1(w): {f1_w:.4f} | F1(macro): {f1_macro:.4f}")
    print(f"- Saved confusion matrix → {cm_path}")
    print(f"- Saved report → {report_path}")

if __name__ == "__main__":
    main()
