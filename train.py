import json, sys, joblib
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score

CSV = "Placement_Data_Full_Class.csv"
FEATS = ["gender", "ssc_p", "ssc_b", "hsc_p", "hsc_b", "hsc_s", "degree_p",
         "degree_t", "workex", "etest_p", "specialisation", "mba_p"]
CAT = ["gender", "ssc_b", "hsc_b", "hsc_s", "degree_t", "workex", "specialisation"]
NUM = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]

print("Loading dataset...")
df = pd.read_csv(CSV)
for c in ["company_type", "job_role"]:
    if c not in df.columns:
        sys.exit(f"Column '{c}' missing. Run: python add_company_labels.py")
# salary / company / role exist only for placed students -> never use them as inputs
X = df[FEATS]
y = (df["status"] == "Placed").astype(int)
pm = y == 1
print(f"{len(df)} students, {pm.sum()} placed")

encoders, Xe = {}, X.copy()
for c in CAT:
    le = LabelEncoder()
    Xe[c] = le.fit_transform(X[c])
    encoders[c] = [str(v) for v in le.classes_]

def RF(): return RandomForestClassifier(n_estimators=200, random_state=42)
def make_lr():
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(categories=[sorted(X[c].unique()) for c in CAT]), CAT)])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000))])

targets = {  # name: (encoded X, raw X, labels)
    "Placement (Placed / Not)": (Xe, X, y),
    "Company type": (Xe[pm], X[pm], df.loc[pm, "company_type"]),
    "Job role": (Xe[pm], X[pm], df.loc[pm, "job_role"]),
}

# ---- Honest benchmarks: 5-fold CV vs. a "always guess the most common class" baseline ----
bench = []
for tname, (Xe_, X_, t) in targets.items():
    k = int(min(5, t.value_counts().min()))
    cv = StratifiedKFold(k, shuffle=True, random_state=42)
    base = t.value_counts(normalize=True).max() * 100
    bench.append({"target": tname, "model": "Baseline (most common)", "cv_mean": round(base, 2), "cv_std": 0.0})
    for mname, m, data in [("Random Forest", RF(), Xe_),
                           ("Gradient Boosting", GradientBoostingClassifier(random_state=42), Xe_),
                           ("Logistic Regression", make_lr(), X_)]:
        s = cross_val_score(m, data, t, cv=cv)
        bench.append({"target": tname, "model": mname,
                      "cv_mean": round(s.mean()*100, 2), "cv_std": round(s.std()*100, 2)})
        print(f"{tname:26s} {mname:20s} {s.mean()*100:6.2f}%  (baseline {base:.1f}%)")

Xtr, Xte, ytr, yte = train_test_split(Xe, y, test_size=0.2, random_state=42, stratify=y)
holdout = accuracy_score(yte, RF().fit(Xtr, ytr).predict(Xte))
print(f"Placement hold-out accuracy: {holdout*100:.2f}%")

# ---- Final models ----
rf = {n: RF().fit(d[0], d[2]) for n, d in targets.items()}
lr = {n: make_lr().fit(d[1], d[2]) for n, d in targets.items()}
rf_place = rf["Placement (Placed / Not)"]
importance = sorted([{"feature": f, "value": round(float(v), 4)}
                     for f, v in zip(Xe.columns, rf_place.feature_importances_)], key=lambda d: -d["value"])

joblib.dump({"place": rf_place, "company": rf["Company type"], "role": rf["Job role"],
             "features": FEATS, "encoders": encoders, "benchmarks": bench, "holdout": holdout,
             "importance": importance, "n_rows": len(df), "n_placed": int(pm.sum())}, "model_bundle.pkl")

def export_lr(pipe):
    p, m = pipe.named_steps["pre"], pipe.named_steps["lr"]
    sc, ohe, W = p.named_transformers_["num"], p.named_transformers_["cat"], m.coef_
    numeric = [{"name": n, "mean": float(sc.mean_[i]), "scale": float(sc.scale_[i]), "coef": W[:, i].tolist()}
               for i, n in enumerate(NUM)]
    cat, k = {}, len(NUM)
    for col, cats in zip(CAT, ohe.categories_):
        cat[col] = {str(c): W[:, k + j].tolist() for j, c in enumerate(cats)}
        k += len(cats)
    return {"classes": [str(c) for c in m.classes_], "intercept": m.intercept_.tolist(),
            "numeric": numeric, "categorical": cat}

dash = {"place": export_lr(lr["Placement (Placed / Not)"]), "company": export_lr(lr["Company type"]),
        "role": export_lr(lr["Job role"]), "benchmarks": bench, "importance": importance[:6],
        "holdout": round(holdout*100, 2), "n_rows": len(df), "n_placed": int(pm.sum())}
with open("dashboard_data.js", "w") as f:
    f.write("window.DASH = " + json.dumps(dash) + ";")
print("✅ Saved model_bundle.pkl and dashboard_data.js")
