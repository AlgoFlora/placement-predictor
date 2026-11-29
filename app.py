import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Campus Placement Intelligence", page_icon="🚀", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(135deg,#4F46E5,#3B82F6);padding:28px;border-radius:15px;
color:white;text-align:center;margin-bottom:20px}
.hero h1{margin:0;font-size:2.2rem}.hero p{margin:6px 0 0;opacity:.9}
</style>""", unsafe_allow_html=True)

B = joblib.load("model_bundle.pkl")
enc, features = B["encoders"], B["features"]

st.markdown('<div class="hero"><h1>🎓 AI-Powered Campus Placement Intelligence</h1>'
            '<p>Placement prediction · company type · job role · recovery roadmap</p></div>',
            unsafe_allow_html=True)

st.header("📊 Model Benchmarks & Explainability")
c1, c2 = st.columns([3, 2])
with c1:
    st.subheader("5-fold cross-validated accuracy")
    bdf = pd.DataFrame(B["benchmarks"]).rename(columns={
        "target": "Target", "model": "Model", "cv_mean": "Accuracy %", "cv_std": "± Std %"})
    st.dataframe(bdf, hide_index=True, width="stretch")
    st.caption(f"{B['n_rows']} students ({B['n_placed']} placed). A model is only useful if it beats the baseline row.")
with c2:
    st.subheader("Top placement predictors")
    imp = pd.Series({d["feature"]: d["value"] for d in B["importance"]}).head(5)
    st.bar_chart(imp, color="#4F46E5")

st.header("🎯 Predict a Student")
a, b, c = st.columns(3)
with a:
    gender = st.selectbox("Gender", enc["gender"])
    ssc_p = st.number_input("10th %", 0.0, 100.0, 75.0)
    ssc_b = st.selectbox("10th Board", enc["ssc_b"])
    hsc_p = st.number_input("12th %", 0.0, 100.0, 70.0)
    hsc_b = st.selectbox("12th Board", enc["hsc_b"])
with b:
    hsc_s = st.selectbox("12th Stream", enc["hsc_s"])
    degree_p = st.number_input("Degree %", 0.0, 100.0, 68.0)
    degree_t = st.selectbox("Degree Field", enc["degree_t"])
    workex = st.selectbox("Work Experience", enc["workex"], index=enc["workex"].index("No"))
with c:
    etest_p = st.number_input("Employability Test %", 0.0, 100.0, 72.0)
    specialisation = st.selectbox("MBA Specialisation", enc["specialisation"])
    mba_p = st.number_input("MBA %", 0.0, 100.0, 65.0)

raw = {"gender": gender, "ssc_p": ssc_p, "ssc_b": ssc_b, "hsc_p": hsc_p, "hsc_b": hsc_b,
       "hsc_s": hsc_s, "degree_p": degree_p, "degree_t": degree_t, "workex": workex,
       "etest_p": etest_p, "specialisation": specialisation, "mba_p": mba_p}
X = pd.DataFrame([{k: (enc[k].index(v) if k in enc else v) for k, v in raw.items()}])[features]

if st.button("🚀 Evaluate & Generate Roadmap", type="primary", width="stretch"):
    p_placed = B["place"].predict_proba(X)[0][1]
    placed = p_placed >= 0.5
    pt = pd.Series(B["company"].predict_proba(X)[0], index=B["company"].classes_).sort_values(ascending=False)
    pr = pd.Series(B["role"].predict_proba(X)[0], index=B["role"].classes_).sort_values(ascending=False)
    combo = sorted(((t, r, a_ * b_) for t, a_ in pt.items() for r, b_ in pr.items()), key=lambda x: -x[2])[:3]

    l, r = st.columns(2)
    with l:
        if placed:
            st.success("### 🎉 Prediction: PLACED")
            st.metric("Placement probability", f"{p_placed*100:.1f}%")
        else:
            st.error("### ⚠️ Prediction: NOT PLACED (at risk)")
            st.metric("Risk probability", f"{(1-p_placed)*100:.1f}%")
        st.markdown("#### 🏢 Most likely company type" + ("" if placed else " (if placed)"))
        st.bar_chart(pt * 100, color="#4F46E5")
        st.markdown("#### 💼 Most likely job role" + ("" if placed else " (if placed)"))
        st.bar_chart(pr * 100, color="#3B82F6")
    with r:
        st.info("### 🥇 Top combined matches (approximate)")
        for t, ro, p in combo:
            st.write(f"• **{t} → {ro}** — {p*100:.1f}%")
        st.caption("Combined = company-type probability × role probability (assumes they are independent).")
        if placed:
            st.write("**Strategy:** keep academic consistency, practise mock interviews, build project depth.")
        else:
            st.warning("### 🛠️ Recovery & upskilling roadmap")
            st.write("""1. **Skills (0–3 months):** pick one stack (web, Python/data, cloud) and build 2–3 GitHub projects.
2. **Alternate paths:** off-campus via Internshala, LinkedIn, Wellfound; open-source or freelance work.
3. **Higher studies / certs:** GATE, CAT or GRE; AWS, Azure or Google Data Analytics certificates.
4. **Aptitude & soft skills:** 1 hour daily of reasoning, quant and mock interviews.""")
