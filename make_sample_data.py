"""Creates a SAMPLE dataset with the same columns as the Kaggle
'Campus Recruitment' file, so the project runs out of the box.
Replace Placement_Data_Full_Class.csv with the real Kaggle file for real results."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 215
df = pd.DataFrame({
    "sl_no": range(1, n + 1),
    "gender": rng.choice(["M", "F"], n, p=[.65, .35]),
    "ssc_p": rng.normal(67, 10, n).clip(40, 90).round(2),
    "ssc_b": rng.choice(["Central", "Others"], n),
    "hsc_p": rng.normal(66, 11, n).clip(38, 97).round(2),
    "hsc_b": rng.choice(["Central", "Others"], n),
    "hsc_s": rng.choice(["Commerce", "Science", "Arts"], n, p=[.5, .42, .08]),
    "degree_p": rng.normal(66, 7, n).clip(50, 91).round(2),
    "degree_t": rng.choice(["Comm&Mgmt", "Sci&Tech", "Others"], n, p=[.55, .37, .08]),
    "workex": rng.choice(["Yes", "No"], n, p=[.35, .65]),
    "etest_p": rng.uniform(50, 98, n).round(2),
    "specialisation": rng.choice(["Mkt&Fin", "Mkt&HR"], n),
    "mba_p": rng.normal(62, 6, n).clip(51, 78).round(2),
})
z = (0.12*(df.ssc_p-65) + 0.04*(df.hsc_p-65) + 0.07*(df.degree_p-65)
     + 1.3*(df.workex == "Yes") + 0.015*(df.etest_p-70) + 0.03*(df.mba_p-62)
     + 0.7 + rng.normal(0, 0.8, n))
df["status"] = np.where(1/(1+np.exp(-z)) > rng.uniform(0, 1, n), "Placed", "Not Placed")
df["salary"] = np.where(df.status == "Placed", rng.normal(290000, 90000, n).clip(200000, 940000).round(-3), np.nan)
from add_company_labels import assign_company_labels
df = assign_company_labels(df)
df.to_csv("Placement_Data_Full_Class.csv", index=False)
print("Sample dataset written:", df.shape)
