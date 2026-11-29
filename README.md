# 🎓 Campus Placement Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/tests-pytest%20passing-brightgreen?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Profile](https://img.shields.io/badge/GitHub-AlgoFlora-181717?logo=github&logoColor=white)](https://github.com/AlgoFlora)

An end-to-end, AI-powered **Campus Placement Intelligence** system that accurately predicts student placement probabilities, forecasts likely company tiers (Product-based, MNC / Service-based, Startup) and specific job roles (Development, QA/Testing, Data/Analytics, Marketing, HR, Finance), and provides an actionable, personalized recovery and upskilling roadmap for at-risk candidates.

Featuring a **dual-interface ecosystem**:
1. 🚀 **Streamlit Web Application** — Interactive, full-featured Python ML interface powered by Random Forest & Gradient Boosting models.
2. ⚡ **Zero-Server Standalone HTML Dashboard** — Ultra-lightweight, client-side inference engine using exported Logistic Regression coefficients running purely in Vanilla JS/HTML5 with light/dark theme support.

---

## 📑 Table of Contents
- [✨ Key Features](#-key-features)
- [🏛️ System Architecture](#️-system-architecture)
- [📊 Machine Learning Methodology](#-machine-learning-methodology)
  - [Model Benchmarks](#5-fold-stratified-cross-validation-benchmarks)
  - [Feature Importance](#top-placement-predictors)
- [📂 Project Structure](#-project-structure)
- [⚡ Quickstart & Installation](#-quickstart--installation)
- [🖥️ Usage Guide](#️-usage-guide)
  - [1. Running the Streamlit App](#1-running-the-streamlit-application)
  - [2. Running the Standalone HTML Dashboard](#2-running-the-standalone-html-dashboard)
  - [3. Training & Exporting Models](#3-training--exporting-models)
- [🧪 Running Tests](#-running-tests)
- [📈 Using Real College Datasets](#-using-real-college-datasets)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [👩‍💻 Author](#-author)

---

## ✨ Key Features

- **🎯 Multi-Target Intelligent Classification**:
  - **Placement Outcome**: Predicts whether a candidate will be placed or not placed.
  - **Company Tier Forecasting**: Identifies likelihood of getting placed in **Product-based**, **MNC / Service-based**, or **Startup** companies.
  - **Job Role Prediction**: Projects best-fit roles across Software Development, Data / Analytics, QA & Testing, Finance / Consulting, Marketing / Sales, and HR / Operations.
  - **Top Combined Matches**: Computes joint probability distribution ($P(\text{Company Type}) \times P(\text{Job Role})$) to recommend ideal career tracks.
- **🔍 Explainable AI & Model Benchmarks**:
  - Transparent 5-Fold Stratified Cross-Validation compared against naive zero-rule majority baselines.
  - Feature importance ranking highlighting academic consistency (SSC, Degree, HSC) vs. work experience vs. MBA specialisation.
- **🛠️ Actionable Upskilling Roadmap**:
  - Automatically activates for at-risk students, providing concrete timelines (0–3 months stack mastery, off-campus channels, certifications, aptitude/soft skills).
- **🌐 Zero-Server Client-Side Inference**:
  - Mathematical model export (`dashboard_data.js`) allows full multinomial logistic regression and softmax computation directly in the user's browser without needing a backend server running.
- **🌓 Responsive Dark / Light UI**:
  - Built-in theme switcher and clean modern card-based interface.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Data["1. Data Pipeline"]
        Raw["Placement Dataset (CSV)"] --> Synthetic["add_company_labels.py (Profile-based Rules)"]
        Synthetic --> Train["train.py (Scikit-Learn Pipeline)"]
    end

    subgraph Modeling["2. ML Training & Validation"]
        Train --> CV["Stratified 5-Fold Cross Validation"]
        CV --> RF["Random Forest Classifier (Streamlit Engine)"]
        CV --> LR["Logistic Regression + OneHot + Scaler"]
        RF --> Bundle["model_bundle.pkl"]
        LR --> JS["dashboard_data.js (Exported Weights & Intercepts)"]
    end

    subgraph Interface["3. Dual-Interface Deployment"]
        Bundle --> App["Streamlit Web App (app.py)"]
        JS --> HTML["Standalone HTML5 Dashboard (index.html)"]
    end

    subgraph Output["4. Insights & Decisions"]
        App & HTML --> P1["Placement Probability (%)"]
        App & HTML --> P2["Company Tier & Role Distribution"]
        App & HTML --> P3["Tailored Upskilling Roadmap"]
    end
```

---

## 📊 Machine Learning Methodology

### 5-Fold Stratified Cross-Validation Benchmarks

Every model is rigorously evaluated against the naive baseline (always guessing the most frequent class):

| Target Task | Evaluated Model | 5-Fold CV Accuracy (%) | Baseline Accuracy (%) |
| :--- | :--- | :---: | :---: |
| **Placement (Placed / Not)** | **Logistic Regression** | **77.67%** | 72.56% |
| | Random Forest | 75.81% | 72.56% |
| | Gradient Boosting | 73.02% | 72.56% |
| **Company Type** | **Logistic Regression** | **63.37%** | 35.90% |
| | Random Forest | 58.25% | 35.90% |
| | Gradient Boosting | 56.31% | 35.90% |
| **Job Role** | **Random Forest** | **33.97%** | 23.08% |
| | Logistic Regression | 32.62% | 23.08% |
| | Gradient Boosting | 31.33% | 23.08% |

*Holdout Test Accuracy (Random Forest)*: **72.09%**

### Top Placement Predictors

Random forest Gini feature importance reveals the strongest factors driving placement:
1. **Secondary School % (`ssc_p`)**: ~21.2%
2. **Degree % (`degree_p`)**: ~19.5%
3. **Higher Secondary % (`hsc_p`)**: ~17.8%
4. **MBA % (`mba_p`)**: ~14.1%
5. **Employability Test % (`etest_p`)**: ~13.4%
6. **Work Experience (`workex`)**: ~6.8%

---

## 📂 Project Structure

```text
placement-predictor/
├── .gitignore                    # Git ignore file for Python, OS, & virtual environments
├── README.md                     # Comprehensive project documentation
├── requirements.txt              # Production & test dependencies
├── app.py                        # Streamlit interactive application
├── index.html                    # Standalone client-side HTML5/CSS3/JS dashboard
├── dashboard_data.js             # Serialized model parameters for zero-server inference
├── train.py                      # Model training, CV evaluation, and bundle exporter
├── add_company_labels.py         # Company tier and role label generator
├── make_sample_data.py           # Sample recruitment dataset generator
├── model_bundle.pkl              # Pre-trained models, encoders, and benchmarks bundle
├── Placement_Data_Full_Class.csv # Primary campus placement dataset
└── tests/
    └── test_placement.py         # Pytest verification test suite
```

---

## ⚡ Quickstart & Installation

### Prerequisites
- **Python 3.10 or higher**
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/AlgoFlora/placement-predictor.git
cd placement-predictor
```

### 2. Set Up Virtual Environment
- **On macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **On Windows:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🖥️ Usage Guide

### 1. Running the Streamlit Application
Launch the rich interactive dashboard with live probability distributions and explainability metrics:
```bash
streamlit run app.py
```
> The application will open automatically in your browser at `http://localhost:8501`.

### 2. Running the Standalone HTML Dashboard
The client-side dashboard requires **no active Python backend**:
- **Option A (VS Code Live Server)**: Right-click `index.html` > select **Open with Live Server**.
- **Option B (Direct Open)**: Double-click `index.html` in your file explorer to open in any modern browser (Chrome, Edge, Firefox, Safari).
- **Option C (Local Python HTTP Server)**:
  ```bash
  python -m http.server 8000
  ```
  Visit `http://localhost:8000/index.html`.

### 3. Training & Exporting Models
If you update `Placement_Data_Full_Class.csv`, retrain the models and export new inference artifacts by running:
```bash
python train.py
```
This automatically updates `model_bundle.pkl` (for Streamlit) and `dashboard_data.js` (for the browser dashboard).

---

## 🧪 Running Tests

The test suite validates data integrity, rule labeling, bundle serialization, and inference pipeline correctness:

```bash
python -m pytest -v
```

Expected output:
```text
tests/test_placement.py::test_dataset_exists_and_valid PASSED            [ 20%]
tests/test_placement.py::test_assign_company_labels PASSED               [ 40%]
tests/test_placement.py::test_model_bundle_structure PASSED              [ 60%]
tests/test_placement.py::test_model_inference PASSED                     [ 80%]
tests/test_placement.py::test_dashboard_data_structure PASSED            [100%]
============================== 5 passed in 4.35s ==============================
```

---

## 📈 Using Real College Datasets

The included `Placement_Data_Full_Class.csv` contains standard academic and recruitment features. To plug in your college's real data:

1. Ensure your CSV contains the following columns:
   - Categorical: `gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex`, `specialisation`, `status`
   - Numerical: `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`
2. **If company type and job roles are known:** Populate `company_type` and `job_role` directly from institutional records.
3. **If company information is not yet recorded:** Run:
   ```bash
   python add_company_labels.py
   ```
4. Re-train the models:
   ```bash
   python train.py
   ```

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feat/amazing-feature`)
3. Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. Push to the branch (`git push origin feat/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👩‍💻 Author

**Shravani Suryawanshi**
- GitHub: [@AlgoFlora](https://github.com/AlgoFlora)
- LinkedIn: [Shravani Suryawanshi](https://www.linkedin.com/in/shravani-suryavanshi-ba7268305)
