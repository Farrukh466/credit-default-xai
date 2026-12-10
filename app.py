import dill
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

st.title("Credit Card Default Prediction with LIME and SHAP")

# ---------- load saved artifacts (the model is NOT retrained here) ----------
@st.cache_resource
def load():
    model = joblib.load("artifacts/model.joblib")
    lime_explainer = dill.load(open("artifacts/lime_explainer.dill", "rb"))
    shap_explainer = dill.load(open("artifacts/shap_explainer.dill", "rb"))
    ranges = pd.read_csv("artifacts/feature_ranges.csv", index_col=0)
    return model, lime_explainer, shap_explainer, ranges

model, lime_explainer, shap_explainer, ranges = load()
features = list(ranges.columns)

# ---------- input form ----------
st.header("Client information")
st.caption("SEX: 1 male, 2 female | EDUCATION: 1 grad school, 2 university, 3 high school, 4 other | "
           "MARRIAGE: 1 married, 2 single, 3 other | PAY_x: -2 no use, -1 paid in full, "
           "0 minimum paid, 1-8 months late")

inputs = {}
cols = st.columns(3)
for k, f in enumerate(features):
    inputs[f] = cols[k % 3].number_input(
        f, min_value=int(ranges.loc['min', f]), max_value=int(ranges.loc['max', f]),
        value=int(ranges.loc['median', f]), step=1)

if st.button("Predict"):
    x = pd.DataFrame([inputs])[features]

    # validation: every value must be inside the range seen in training
    bad = [f for f in features if not ranges.loc['min', f] <= x[f][0] <= ranges.loc['max', f]]
    if bad:
        st.error(f"Values out of range: {bad}")
        st.stop()

    # ---------- prediction ----------
    proba = model.predict_proba(x)[0]
    st.header("Prediction")
    st.write("Predicted class:", "**Default**" if proba[1] >= 0.5 else "**No default**")
    st.write(f"P(no default) = {proba[0]:.3f},  P(default) = {proba[1]:.3f}")

    # ---------- LIME ----------
    exp = lime_explainer.explain_instance(x.values[0], model.predict_proba, num_features=len(features))
    lime_w = pd.Series(dict(exp.as_map()[1]))
    lime_w.index = [features[j] for j in lime_w.index]

    st.header("LIME explanation")
    st.pyplot(exp.as_pyplot_figure())
    st.write(f"Local fidelity R² = {exp.score:.3f}")
    st.write(f"Black-box prediction = {exp.predict_proba[1]:.4f},  "
             f"LIME surrogate prediction = {exp.local_pred[0]:.4f}")

    # ---------- SHAP ----------
    sv = shap_explainer(x)
    if len(sv.shape) == 3:
        sv = sv[:, :, 1]
    shap_v = pd.Series(sv.values[0], index=features)
    base = sv.base_values[0]
    reconstructed = base + shap_v.sum()

    st.header("SHAP explanation")
    fig = plt.figure()
    shap.plots.waterfall(sv[0], show=False)
    st.pyplot(fig)
    st.write("Scale: **probability of default**")
    st.write(f"Baseline (expected value) = {base:.4f}")
    st.write(f"Reconstructed output = {reconstructed:.4f},  model output = {proba[1]:.4f}")
    st.write(f"Absolute reconstruction error = {abs(reconstructed - proba[1]):.2e}")

    # ---------- agreement ----------
    top_lime = list(lime_w.abs().nlargest(3).index)
    top_shap = list(shap_v.abs().nlargest(3).index)
    shared = [f for f in top_lime if f in top_shap]

    st.header("LIME vs SHAP")
    st.write("Top-3 LIME:", top_lime)
    st.write("Top-3 SHAP:", top_shap)
    st.write(f"Top-3 agreement = {len(shared) / 3:.2f}")
    if shared:
        same = np.mean([np.sign(lime_w[f]) == np.sign(shap_v[f]) for f in shared])
        st.write(f"Directional agreement = {same:.2f}")

    # ---------- plain language ----------
    up = shap_v[shap_v > 0].nlargest(3).index.tolist()
    down = shap_v[shap_v < 0].nsmallest(3).index.tolist()
    st.header("In simple words")
    st.write(f"The model gives this client a {proba[1]:.0%} chance of missing next month's payment. "
             f"The factors that increased the risk most are {', '.join(up) or 'none'}, and the factors "
             f"that decreased it most are {', '.join(down) or 'none'}. "
             f"LIME and SHAP agree on {len(shared)} of their top 3 factors.")
    st.info("Limitations: these explanations show how the model behaves, not what causes default. "
            "LIME is an approximation and can change slightly between runs, especially when R² is low. "
            "SHAP values depend on the background data. Related features (such as the monthly bill "
            "amounts) can share importance. The model was trained on 2005 data from Taiwan.")
