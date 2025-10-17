# src/train_model.py
import os, joblib, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
OUT_DIR  = os.path.join(BASE_DIR, "outputs")

# Load preprocessed TF-IDF data
X_train, X_test, y_train, y_test = joblib.load(os.path.join(OUT_DIR, "tfidf_data.joblib"))

models = {
    "LogisticRegression": LogisticRegression(max_iter=300, solver="lbfgs", multi_class="auto"),
    "LinearSVM":          LinearSVC(),
    "NaiveBayes":         MultinomialNB(),
    "RandomForest":       RandomForestClassifier(n_estimators=150, max_depth=None, random_state=42),
}

results = []
best_model, best_score = None, 0.0

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")
    elapsed = time.time() - start
    results.append({"Model": name, "Accuracy": acc, "F1": f1, "Time_sec": round(elapsed, 2)})
    print(f"{name}: Accuracy={acc:.4f}  F1={f1:.4f}  ({elapsed:.1f}s)")
    if acc > best_score:
        best_model, best_score = model, acc

# Save comparison table
results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
results_df.to_csv(os.path.join(OUT_DIR, "03_model_comparison.csv"), index=False)
print("\nModel comparison:\n", results_df)

# Save best model
best_name = results_df.iloc[0]["Model"]
joblib.dump(best_model, os.path.join(OUT_DIR, f"best_model_{best_name}.joblib"))
print(f"\n✅ Best model saved → outputs/best_model_{best_name}.joblib")

# Show detailed report for best model
y_pred_best = best_model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred_best))
