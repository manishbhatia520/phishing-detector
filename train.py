"""Train and compare 6 classifiers (+ Information Gain feature selection) for phishing website detection.

Usage:
    python train.py                      # top-10 features by information gain
    python train.py --top 0              # use all features
Dataset: data/Phishing_Legitimate_full.csv (10,000 websites, 48 features, CLASS_LABEL: 1 = phishing, 0 = legitimate)
"""
import argparse, json, os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/Phishing_Legitimate_full.csv")
p.add_argument("--top", type=int, default=10, help="top-N features by information gain (0 = all)")
args = p.parse_args()
for d in ("models", "reports"):
    os.makedirs(d, exist_ok=True)

df = pd.read_csv(args.data)
df = df.drop(columns=[c for c in df.columns if c.lower() in ("index", "id")], errors="ignore")
target = next(c for c in df.columns if c.lower() in ("class_label", "result", "class", "label"))
X, y = df.drop(columns=[target]), df[target]
y = (y == 1).astype(int) if target.lower() == "class_label" else (y == -1).astype(int)   # 1 = phishing
print(f"Rows: {len(df)}  Features: {X.shape[1]}  Phishing share: {y.mean():.2%}")

# Step 1: feature selection with Information Gain (mutual information)
ig = pd.Series(mutual_info_classif(X, y, random_state=42), index=X.columns).sort_values(ascending=False)
feats = X.columns.tolist() if args.top <= 0 else ig.head(args.top).index.tolist()
print("\nTop features by information gain:\n", ig.head(10).round(4))
ig.head(10)[::-1].plot.barh(figsize=(7, 4), title="Top 10 features by Information Gain")
plt.tight_layout(); plt.savefig("reports/top_features.png", dpi=150); plt.close()

# Step 2: 80/20 split (same as the studied paper)
X_tr, X_te, y_tr, y_te = train_test_split(X[feats], y, test_size=0.2, random_state=42, stratify=y)

models = {
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, eval_metric="logloss", random_state=42),
}

# Step 3: train + evaluate (phishing = positive class, so Recall = share of phishing sites caught)
rows, fitted = [], {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    cv = cross_val_score(m, X[feats], y, cv=5).mean()
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(y_te, pred) * 100,
                 "Precision": precision_score(y_te, pred) * 100,
                 "Recall": recall_score(y_te, pred) * 100,
                 "F1": f1_score(y_te, pred) * 100,
                 "5-fold CV Acc": cv * 100})
    fitted[name] = m
res = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).round(2)
print("\n", res.to_string(index=False))
res.to_csv("reports/results.csv", index=False)

# Step 4: save best model, input metadata for the app, example rows and confusion matrix
best = res.iloc[0]["Model"]
info = {}
for f in feats:
    vals = set(X[f].unique())
    if vals <= {0, 1}:
        info[f] = {"kind": "binary", "default": int(X[f].median())}
    elif vals <= {-1, 0, 1}:
        info[f] = {"kind": "ternary", "default": 0}
    elif np.allclose(X[f], X[f].round()):
        info[f] = {"kind": "int", "min": int(X[f].min()), "max": int(X[f].max()), "default": int(X[f].median())}
    else:
        info[f] = {"kind": "float", "min": float(X[f].min()), "max": float(X[f].max()), "default": float(X[f].median())}
joblib.dump({"model": fitted[best], "features": feats, "name": best, "info": info}, "models/best_model.joblib")
test = X_te.assign(y=y_te)
examples = {"Phishing sample": test[test.y == 1].iloc[0][feats].to_dict(),
            "Legitimate sample": test[test.y == 0].iloc[0][feats].to_dict()}
json.dump(examples, open("models/examples.json", "w"), indent=2)
cm = confusion_matrix(y_te, fitted[best].predict(X_te))
plt.figure(figsize=(4, 3.5)); plt.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    plt.text(j, i, v, ha="center", va="center")
plt.xticks([0, 1], ["Legit", "Phishing"]); plt.yticks([0, 1], ["Legit", "Phishing"])
plt.title(f"{best} - confusion matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()
print(f"\nBest model: {best}  (saved to models/best_model.joblib)")
