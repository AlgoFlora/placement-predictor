"""Adds two columns to the placement CSV:
   company_type : MNC / Service-based | Product-based | Startup
   job_role     : Development | QA / Testing | Data / Analytics | Marketing / Sales | HR / Operations | Finance / Consulting
The Kaggle dataset has NO such columns, so these labels are SIMULATED from
profile-based rules plus randomness. A model trained on them learns these rules,
not real hiring behaviour. For real results, fill these two columns from your
college's actual placement records (same column names) and skip this script.
Usage:  python add_company_labels.py"""
import sys
import numpy as np
import pandas as pd

CSV = "Placement_Data_Full_Class.csv"
TYPES = ["MNC / Service-based", "Product-based", "Startup"]
ROLES = ["Development", "QA / Testing", "Data / Analytics",
         "Marketing / Sales", "HR / Operations", "Finance / Consulting"]


def _pick(rng, scores, labels):
    s = np.exp(np.array(scores, float) - np.max(scores))
    return labels[rng.choice(len(labels), p=s / s.sum())]


def assign_company_labels(df, seed=7):
    rng = np.random.default_rng(seed)
    types, roles = [], []
    for _, r in df.iterrows():
        if r["status"] != "Placed":          # only placed students have a company
            types.append(np.nan); roles.append(np.nan); continue
        strong = ((r.degree_p - 65)/10 + (r.mba_p - 62)/8
                  + (r.etest_p - 70)/20 + (r.ssc_p - 65)/15)
        tech = float(r.degree_t == "Sci&Tech")
        hi_test, lo_test = float(r.etest_p >= 75), float(r.etest_p < 70)
        fin, hr = float(r.specialisation == "Mkt&Fin"), float(r.specialisation == "Mkt&HR")
        types.append(_pick(rng, [0.5, 1.2*strong - 0.2,
                                 0.8*float(r.workex == "Yes") + 0.3 - 0.2*strong], TYPES))
        roles.append(_pick(rng, [
            1.8*tech + 0.5*hi_test + 0.3*strong - 0.5,     # Development
            1.0*tech + 0.5*lo_test - 0.3*strong - 0.3,     # QA / Testing
            0.8*tech + 0.6*hi_test + 0.3*strong - 0.6,     # Data / Analytics
            0.8 - 1.5*tech,                                # Marketing / Sales
            1.4*hr - 1.0*tech + 0.2,                       # HR / Operations
            1.4*fin - 1.0*tech + 0.3*strong,               # Finance / Consulting
        ], ROLES))
    out = df.copy()
    out["company_type"], out["job_role"] = types, roles
    return out


if __name__ == "__main__":
    df = pd.read_csv(CSV)
    if "company_type" in df.columns:
        sys.exit("CSV already has company_type / job_role. Nothing to do.")
    df.to_csv("Placement_Data_Original_backup.csv", index=False)
    assign_company_labels(df).to_csv(CSV, index=False)
    print("Added SIMULATED company_type and job_role columns (backup saved).")
