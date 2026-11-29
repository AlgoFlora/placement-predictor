import os
import json
import joblib
import pandas as pd
import numpy as np
import pytest
from add_company_labels import assign_company_labels, TYPES, ROLES

CSV_FILE = "Placement_Data_Full_Class.csv"
MODEL_BUNDLE = "model_bundle.pkl"
DASHBOARD_DATA = "dashboard_data.js"
FEATS = ["gender", "ssc_p", "ssc_b", "hsc_p", "hsc_b", "hsc_s", "degree_p",
         "degree_t", "workex", "etest_p", "specialisation", "mba_p"]

def test_dataset_exists_and_valid():
    assert os.path.exists(CSV_FILE), f"{CSV_FILE} must exist"
    df = pd.read_csv(CSV_FILE)
    assert len(df) > 0, "Dataset should not be empty"
    for feat in FEATS:
        assert feat in df.columns, f"Feature {feat} missing in dataset"
    assert "status" in df.columns, "'status' column missing in dataset"
    assert "company_type" in df.columns, "'company_type' column missing in dataset"
    assert "job_role" in df.columns, "'job_role' column missing in dataset"

def test_assign_company_labels():
    sample_df = pd.DataFrame({
        "status": ["Placed", "Not Placed", "Placed"],
        "degree_p": [70.0, 50.0, 80.0],
        "mba_p": [65.0, 55.0, 75.0],
        "etest_p": [75.0, 60.0, 85.0],
        "ssc_p": [70.0, 55.0, 85.0],
        "degree_t": ["Sci&Tech", "Comm&Mgmt", "Sci&Tech"],
        "specialisation": ["Mkt&Fin", "Mkt&HR", "Mkt&Fin"],
        "workex": ["Yes", "No", "Yes"]
    })
    labeled = assign_company_labels(sample_df, seed=42)
    assert "company_type" in labeled.columns
    assert "job_role" in labeled.columns
    # Placed should have values, Not Placed should be NaN
    assert pd.isna(labeled.loc[1, "company_type"])
    assert pd.isna(labeled.loc[1, "job_role"])
    assert labeled.loc[0, "company_type"] in TYPES
    assert labeled.loc[0, "job_role"] in ROLES

def test_model_bundle_structure():
    assert os.path.exists(MODEL_BUNDLE), f"{MODEL_BUNDLE} must exist"
    bundle = joblib.load(MODEL_BUNDLE)
    expected_keys = ["place", "company", "role", "features", "encoders", "benchmarks", "importance", "holdout", "n_rows", "n_placed"]
    for k in expected_keys:
        assert k in bundle, f"Key {k} missing from model bundle"

def test_model_inference():
    bundle = joblib.load(MODEL_BUNDLE)
    enc = bundle["encoders"]
    features = bundle["features"]
    
    raw = {
        "gender": enc["gender"][0],
        "ssc_p": 75.0,
        "ssc_b": enc["ssc_b"][0],
        "hsc_p": 70.0,
        "hsc_b": enc["hsc_b"][0],
        "hsc_s": enc["hsc_s"][0],
        "degree_p": 68.0,
        "degree_t": enc["degree_t"][0],
        "workex": enc["workex"][0],
        "etest_p": 72.0,
        "specialisation": enc["specialisation"][0],
        "mba_p": 65.0
    }
    X = pd.DataFrame([{k: (enc[k].index(v) if k in enc else v) for k, v in raw.items()}])[features]
    
    # Test placement predictor
    prob_placed = bundle["place"].predict_proba(X)[0]
    assert len(prob_placed) == 2
    assert np.isclose(np.sum(prob_placed), 1.0)
    
    # Test company predictor
    prob_company = bundle["company"].predict_proba(X)[0]
    assert np.isclose(np.sum(prob_company), 1.0)
    
    # Test role predictor
    prob_role = bundle["role"].predict_proba(X)[0]
    assert np.isclose(np.sum(prob_role), 1.0)

def test_dashboard_data_structure():
    assert os.path.exists(DASHBOARD_DATA), f"{DASHBOARD_DATA} must exist"
    with open(DASHBOARD_DATA, "r", encoding="utf-8") as f:
        content = f.read().strip()
    assert content.startswith("window.DASH = ")
    json_str = content.replace("window.DASH = ", "").rstrip(";")
    dash = json.loads(json_str)
    for k in ["place", "company", "role", "benchmarks", "importance", "holdout", "n_rows", "n_placed"]:
        assert k in dash, f"Key {k} missing in dashboard_data.js"
