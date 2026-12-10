import dill
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import shap
import streamlit as st

st.set_page_config(page_title="Credit Risk Checker", page_icon="💳", layout="wide",
                   initial_sidebar_state="expanded")

NAVY, BLUE, GREEN, AMBER, RED = "#1d3557", "#457b9d", "#2a9d8f", "#e9a23b", "#e4572e"

# =====================================================================
# Styling
# =====================================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {{
    font-family: 'Inter', sans-serif;}}
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 1.5rem; max-width: 1250px;}}
h1, h2, h3 {{color: {NAVY}; font-weight: 700;}}

.hero {{background: linear-gradient(120deg, {NAVY} 0%, {BLUE} 100%); border-radius: 20px;
        padding: 2.2rem 2.5rem; color: white; box-shadow: 0 10px 30px rgba(29,53,87,.25);}}
.hero h1 {{color: white; font-size: 2.3rem; margin: 0 0 .5rem 0; font-weight: 800;}}
.hero p {{color: #dbe8f3; font-size: 1.1rem; margin: 0; max-width: 780px;}}
.hero .tag {{display: inline-block; background: rgba(255,255,255,.18); color: white;
             padding: .25rem .8rem; border-radius: 999px; font-size: .85rem; margin-bottom: .9rem;}}

.card {{background: white; border: 1px solid #e5eaf2; border-radius: 16px; padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 10px rgba(15,23,42,.05); height: 100%;}}
.card h4 {{margin: 0 0 .3rem 0; color: {NAVY};}}
.card p {{margin: 0; color: #475569; font-size: .95rem;}}
.step-num {{display: inline-flex; width: 30px; height: 30px; border-radius: 50%; background: {NAVY};
            color: white; align-items: center; justify-content: center; font-weight: 700;
            margin-bottom: .5rem;}}

.verdict {{border-radius: 18px; padding: 1.6rem 1.8rem; color: white;
           box-shadow: 0 8px 24px rgba(15,23,42,.12);}}
.verdict .label {{font-size: .9rem; opacity: .9; text-transform: uppercase; letter-spacing: .08em;}}
.verdict h2 {{color: white; font-size: 2.2rem; margin: .2rem 0 .5rem 0;}}
.verdict p {{color: white; font-size: 1.05rem; margin: 0;}}
.v-low {{background: linear-gradient(120deg, #23867a, {GREEN});}}
.v-medium {{background: linear-gradient(120deg, #d48a1c, {AMBER});}}
.v-high {{background: linear-gradient(120deg, #b23a26, {RED});}}

.story {{background: #f1f6fb; border-radius: 14px; padding: 1.1rem 1.3rem; color: #1e293b;
         font-size: 1.05rem; line-height: 1.65; border-left: 5px solid {BLUE};}}
.reason {{background: white; border: 1px solid #e5eaf2; border-left: 6px solid; border-radius: 12px;
          padding: .75rem 1rem; margin-bottom: .6rem; color: #1e293b;}}
.reason .what {{font-weight: 600;}}
.reason .effect {{font-size: .9rem; color: #475569;}}
.r-up {{border-left-color: {RED};}}
.r-down {{border-left-color: {GREEN};}}

.badge {{display: inline-block; padding: .35rem .95rem; border-radius: 999px; font-weight: 600;
         color: white; font-size: .95rem; margin-bottom: .6rem;}}
.whatif {{background: white; border: 1px solid #e5eaf2; border-radius: 14px; padding: 1rem 1.2rem;
          text-align: center; height: 100%;}}
.whatif .big {{font-size: 1.9rem; font-weight: 800;}}
.whatif .small {{font-size: .9rem; color: #475569;}}
.footer {{text-align: center; color: #94a3b8; font-size: .85rem; margin-top: 2.5rem;}}

div[data-testid="stFormSubmitButton"] button {{background: {NAVY}; border: none; color: white;
    font-size: 1.1rem; font-weight: 600; padding: .75rem; border-radius: 12px;}}
div[data-testid="stFormSubmitButton"] button:hover {{background: {BLUE}; color: white;}}
div[data-testid="stForm"] {{background: white; border-radius: 18px; border: 1px solid #e5eaf2;
    box-shadow: 0 2px 10px rgba(15,23,42,.05); padding: 1.4rem 1.6rem;}}
button[data-baseweb="tab"] {{font-size: 1rem; font-weight: 600;}}
</style>
""", unsafe_allow_html=True)

# =====================================================================
# Plain-language names for the dataset columns
# =====================================================================
MONTHS = ["September", "August", "July", "June", "May", "April"]
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

LABELS = {"LIMIT_BAL": "Credit limit", "SEX": "Gender", "EDUCATION": "Education",
          "MARRIAGE": "Marital status", "AGE": "Age"}
for m, c in zip(MONTHS, PAY_COLS):
    LABELS[c] = f"Payment in {m}"
for i, m in enumerate(MONTHS, start=1):
    LABELS[f"BILL_AMT{i}"] = f"Bill in {m}"
    LABELS[f"PAY_AMT{i}"] = f"Amount paid in {m}"

CODES = {"SEX": {1: "Male", 2: "Female"},
         "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
         "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"}}
STATUS = {-2: "⚪ Did not use the card", -1: "✅ Paid the full bill", 0: "🟡 Paid only the minimum",
          1: "🔴 1 month late", 2: "🔴 2 months late", 3: "🔴 3 months late", 4: "🔴 4 months late",
          5: "🔴 5 months late", 6: "🔴 6 months late", 7: "🔴 7 months late", 8: "🔴 8+ months late"}


def value_text(f, v):
    v = int(v)
    if f in CODES:
        return CODES[f][v]
    if f in PAY_COLS:
        return STATUS[v][2:]
    if f == "AGE":
        return f"{v} years old"
    return f"NT$ {v:,}"


# =====================================================================
# Load saved model and explainers (nothing is retrained in this app)
# =====================================================================
@st.cache_resource
def load():
    model = joblib.load("artifacts/model.joblib")
    lime_explainer = dill.load(open("artifacts/lime_explainer.dill", "rb"))
    shap_explainer = dill.load(open("artifacts/shap_explainer.dill", "rb"))
    ranges = pd.read_csv("artifacts/feature_ranges.csv", index_col=0)
    try:
        test = pd.read_csv("experiments/test_results.csv").set_index("Model")
    except Exception:
        test = None
    return model, lime_explainer, shap_explainer, ranges, test


model, lime_explainer, shap_explainer, ranges, test_results = load()
features = list(ranges.columns)
model_name = {"RandomForestClassifier": "Random Forest", "LGBMClassifier": "LightGBM"}.get(
    type(model).__name__, type(model).__name__)


def clip(f, v):
    return int(np.clip(v, ranges.loc["min", f], ranges.loc["max", f]))


# =====================================================================
# Example customers
# =====================================================================
EXAMPLES = {
    "reliable": dict(LIMIT_BAL=300000, SEX=2, EDUCATION=1, MARRIAGE=1, AGE=40,
                     **{c: -1 for c in PAY_COLS},
                     **{f"BILL_AMT{i}": 15000 for i in range(1, 7)},
                     **{f"PAY_AMT{i}": 15000 for i in range(1, 7)}),
    "typical": None,
    "struggling": dict(LIMIT_BAL=50000, SEX=1, EDUCATION=3, MARRIAGE=2, AGE=26,
                       **{c: 2 for c in PAY_COLS},
                       **{f"BILL_AMT{i}": 48000 for i in range(1, 7)},
                       **{f"PAY_AMT{i}": 0 for i in range(1, 7)}),
}


def fill(values):
    for f in features:
        v = values[f] if values is not None else ranges.loc["median", f]
        st.session_state[f] = clip(f, v)
    st.session_state.pop("result", None)


if "LIMIT_BAL" not in st.session_state:
    fill(None)

# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("### 💳 About this tool")
    st.write("This tool estimates how likely a credit-card customer is to **miss next month's "
             "payment**, and explains **why** in plain language.")
    st.markdown("##### How good is it?")
    if test_results is not None and model_name in test_results.index:
        r = test_results.loc[model_name]
        s1, s2 = st.columns(2)
        s1.metric("Accuracy", f"{r['Accuracy']:.0%}", help="Share of correct predictions on "
                  "customers the tool had never seen before.")
        s2.metric("ROC-AUC", f"{r['ROC-AUC']:.2f}", help="How well the tool ranks risky customers "
                  "above safe ones (1.0 = perfect, 0.5 = guessing).")
    st.caption(f"Model: {model_name}, trained on 30,000 real customers (Taiwan, 2005).")
    st.divider()
    st.markdown("##### 🔒 Privacy")
    st.caption("Nothing you type is saved. The model is loaded from saved files and is never "
               "retrained here.")
    st.markdown("##### 💱 Currency")
    st.caption("All amounts are in New Taiwan Dollars (NT$).")

# =====================================================================
# Header
# =====================================================================
st.markdown("""
<div class="hero">
  <span class="tag">Explainable AI · Credit risk</span>
  <h1>💳 Credit Card Default Risk Checker</h1>
  <p>Find out how likely a customer is to miss next month's credit-card payment, and see in
  simple words <b>which details led to that result</b>.</p>
</div>
""", unsafe_allow_html=True)
st.write("")

s1, s2, s3 = st.columns(3)
for col, n, title, text in [
        (s1, 1, "Describe the customer", "Pick a ready-made example or fill in the form below."),
        (s2, 2, "Get the risk", "The tool estimates the chance of a missed payment."),
        (s3, 3, "Understand why", "See the reasons behind the result, and how sure we can be.")]:
    col.markdown(f'<div class="card"><div class="step-num">{n}</div><h4>{title}</h4>'
                 f'<p>{text}</p></div>', unsafe_allow_html=True)

# =====================================================================
# Step 1 - quick examples
# =====================================================================
st.write("")
st.markdown("### ① Describe the customer")
st.caption("Not sure what to enter? Start from an example, then change anything you like.")
e1, e2, e3 = st.columns(3)
if e1.button("🟢  Reliable payer", width="stretch", help="Pays the full bill every month"):
    fill(EXAMPLES["reliable"]); st.rerun()
if e2.button("🔵  Typical customer", width="stretch", help="Typical values from our data"):
    fill(EXAMPLES["typical"]); st.rerun()
if e3.button("🔴  Struggling payer", width="stretch", help="Has been late and pays nothing"):
    fill(EXAMPLES["struggling"]); st.rerun()


def rng(f):
    return dict(min_value=int(ranges.loc["min", f]), max_value=int(ranges.loc["max", f]))


with st.form("form", border=False):
    st.caption("The form has **three tabs**. Typical values are already filled in, so you only need "
               "to change what you know.")
    t1, t2, t3 = st.tabs(["👤  Personal details", "📅  Payment history", "🧾  Bills & payments"])

    with t1:
        a, b = st.columns(2)
        a.slider("Credit limit (NT$)", step=10000, key="LIMIT_BAL", format="NT$ %d",
                 help="The maximum amount the customer is allowed to spend on the card.",
                 **rng("LIMIT_BAL"))
        b.slider("Age", key="AGE", help="Age of the customer in years.", **rng("AGE"))
        c, d, e = st.columns(3)
        c.radio("Gender", [1, 2], format_func=CODES["SEX"].get, key="SEX", horizontal=True)
        d.selectbox("Education", [1, 2, 3, 4], format_func=CODES["EDUCATION"].get, key="EDUCATION")
        e.radio("Marital status", [1, 2, 3], format_func=CODES["MARRIAGE"].get, key="MARRIAGE",
                horizontal=True)

    with t2:
        st.caption("How did the customer handle the credit-card bill in each of the last 6 months?")
        cols = st.columns(3)
        for k, (m, col) in enumerate(zip(MONTHS, PAY_COLS)):
            cols[k % 3].selectbox(f"{m}{' (most recent)' if k == 0 else ''}", list(STATUS),
                                  format_func=STATUS.get, key=col)

    with t3:
        st.caption("The bill the customer received each month, and how much of it they actually paid.")
        h1, h2, h3 = st.columns([1.2, 2, 2])
        h1.markdown("**Month**"); h2.markdown("**Bill received (NT$)**"); h3.markdown("**Amount paid (NT$)**")
        for i, m in enumerate(MONTHS, start=1):
            r1, r2, r3 = st.columns([1.2, 2, 2])
            r1.markdown(f"<div style='padding-top:.55rem;font-weight:500'>{m}</div>",
                        unsafe_allow_html=True)
            r2.number_input(f"Bill in {m}", step=1000, key=f"BILL_AMT{i}",
                            label_visibility="collapsed", **rng(f"BILL_AMT{i}"))
            r3.number_input(f"Paid in {m}", step=1000, key=f"PAY_AMT{i}",
                            label_visibility="collapsed", **rng(f"PAY_AMT{i}"))

    st.write("")
    submitted = st.form_submit_button("🔍  Check this customer's risk", width="stretch")


# =====================================================================
# Prediction + explanations
# =====================================================================
def predict(xdf):
    return float(model.predict_proba(xdf)[0, 1])


def analyse(x):
    p = predict(x)
    lime_explainer.random_state = np.random.RandomState(42)           # same input -> same answer
    if getattr(lime_explainer, "discretizer", None) is not None:
        lime_explainer.discretizer.random_state = np.random.RandomState(42)
    exp = lime_explainer.explain_instance(x.values[0], model.predict_proba, num_features=len(features))
    lime_w = pd.Series(dict(exp.as_map()[1]))
    lime_w.index = [features[j] for j in lime_w.index]

    sv = shap_explainer(x)
    if len(sv.shape) == 3:                                              # Random Forest: keep class 1
        sv = sv[:, :, 1]
    return dict(x=x, p=p, exp=exp, lime_w=lime_w.reindex(features).fillna(0),
                lime_r2=float(exp.score), lime_local=float(exp.local_pred[0]), sv=sv,
                shap_v=pd.Series(sv.values[0], index=features), base=float(sv.base_values[0]))


if submitted:
    x = pd.DataFrame([{f: st.session_state[f] for f in features}])[features]
    problems = [f"**{LABELS[f]}** must be between {ranges.loc['min', f]:,.0f} and "
                f"{ranges.loc['max', f]:,.0f}." for f in features
                if not ranges.loc["min", f] <= x[f][0] <= ranges.loc["max", f]]
    if x["LIMIT_BAL"][0] <= 0:
        problems.append("**Credit limit** must be greater than zero.")
    if problems:
        st.error("Please check these values:\n\n" + "\n".join(f"- {p}" for p in problems))
        st.stop()
    with st.spinner("Analysing the customer..."):
        st.session_state["result"] = analyse(x)

if "result" not in st.session_state:
    st.info("👆 Choose an example or fill in the form, then press **Check this customer's risk**.")
    st.stop()

R = st.session_state["result"]
x, p, base, shap_v, lime_w = R["x"], R["p"], R["base"], R["shap_v"], R["lime_w"]
row = x.iloc[0]
top_lime = list(lime_w.abs().nlargest(3).index)
top_shap = list(shap_v.abs().nlargest(3).index)
shared = [f for f in top_lime if f in top_shap]
direction = np.mean([np.sign(lime_w[f]) == np.sign(shap_v[f]) for f in shared]) if shared else np.nan

# =====================================================================
# Step 2 - the result
# =====================================================================
st.write("")
st.markdown("### ② The result")

if p < 0.2:
    level, css, color, msg = "Low risk", "v-low", GREEN, "This customer will most likely pay next month's bill."
elif p < 0.5:
    level, css, color, msg = ("Medium risk", "v-medium", AMBER,
                              "This customer will probably pay, but there are some warning signs.")
else:
    level, css, color, msg = "High risk", "v-high", RED, "This customer is likely to miss next month's payment."

left, right = st.columns([1.1, 1])
with left:
    compare = "higher" if p > base else "lower"
    st.markdown(f"""
    <div class="verdict {css}">
      <div class="label">Our assessment</div>
      <h2>{level}</h2>
      <p>{msg}</p>
      <p style="margin-top:.8rem;opacity:.95">Chance of missing the payment: <b>{p:.0%}</b>
      · {compare} than an average customer ({base:.0%})</p>
    </div>""", unsafe_allow_html=True)
    st.write("")
    m1, m2 = st.columns(2)
    m1.markdown(f'<div class="card"><p>Chance of paying on time</p>'
                f'<div style="font-size:1.9rem;font-weight:800;color:{NAVY}">{1 - p:.0%}</div></div>',
                unsafe_allow_html=True)
    m2.markdown(f'<div class="card"><p>Final decision</p>'
                f'<div style="font-size:1.25rem;font-weight:700;color:{color};padding-top:.5rem">'
                f'{"⚠️ Likely to miss" if p >= 0.5 else "✅ Likely to pay"}</div></div>',
                unsafe_allow_html=True)
    st.caption("The tool flags a customer when the chance of missing the payment is 50% or more.")

with right:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100,
        number={"suffix": "%", "font": {"size": 48, "color": color}},
        gauge={"axis": {"range": [0, 100], "ticksuffix": "%"},
               "bar": {"color": color, "thickness": 0.3},
               "steps": [{"range": [0, 20], "color": "#d9f2ee"},
                         {"range": [20, 50], "color": "#fcefd6"},
                         {"range": [50, 100], "color": "#fadcd6"}],
               "threshold": {"line": {"color": NAVY, "width": 4}, "thickness": 0.85,
                             "value": base * 100}}))
    gauge.update_layout(height=280, margin=dict(l=35, r=35, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})
    st.caption(f"🟩 Low (under 20%) · 🟨 Medium (20–50%) · 🟥 High (50% or more) · "
               f"the dark line marks an average customer ({base:.0%}).")

# =====================================================================
# Step 3 - why?
# =====================================================================
st.write("")
st.markdown("### ③ Why did the tool decide this?")


def sentence(f, v):
    verb = "raised" if v > 0 else "lowered"
    return f"**{LABELS[f]}** ({value_text(f, row[f])}), which {verb} the risk by {abs(v) * 100:.1f} points"


main = shap_v.abs().nlargest(3).index
story = (f"An average customer has about a <b>{base:.0%}</b> chance of missing a payment. "
         f"For this customer the chance is <b>{p:.0%}</b>. The most important reason is "
         + sentence(main[0], shap_v[main[0]]).replace("**", "<b>", 1).replace("**", "</b>", 1) + ". "
         + "Other important details are "
         + " and ".join(sentence(f, shap_v[f]).replace("**", "<b>", 1).replace("**", "</b>", 1)
                        for f in main[1:]) + ".")
st.markdown(f'<div class="story">💬 {story}</div>', unsafe_allow_html=True)
st.write("")

tab_reasons, tab_journey, tab_second, tab_whatif, tab_help, tab_tech = st.tabs(
    ["🔍 Main reasons", "📈 Step by step", "🤝 Second opinion", "🔄 What if?",
     "📘 How to read this", "🔬 Technical details"])

# ---------- main reasons (SHAP) ----------
with tab_reasons:
    up = shap_v[shap_v > 0.001].nlargest(4)
    down = shap_v[shap_v < -0.001].nsmallest(4)
    cu, cd = st.columns(2)
    with cu:
        st.markdown("#### 🔺 Details that **increased** the risk")
        if up.empty:
            st.success("No detail increased the risk noticeably.")
        for f, v in up.items():
            st.markdown(f'<div class="reason r-up"><div class="what">{LABELS[f]}: {value_text(f, row[f])}</div>'
                        f'<div class="effect">increased the chance by <b>{v * 100:.1f}</b> points</div></div>',
                        unsafe_allow_html=True)
    with cd:
        st.markdown("#### 🔻 Details that **decreased** the risk")
        if down.empty:
            st.info("No detail decreased the risk noticeably.")
        for f, v in down.items():
            st.markdown(f'<div class="reason r-down"><div class="what">{LABELS[f]}: {value_text(f, row[f])}</div>'
                        f'<div class="effect">decreased the chance by <b>{abs(v) * 100:.1f}</b> points</div></div>',
                        unsafe_allow_html=True)
    st.caption("A “point” is one percentage point. For example, going from 20% to 25% is +5 points. "
               "These reasons were calculated with a method called SHAP.")


def bar_chart(values, title, n=10):
    s = values.reindex(values.abs().sort_values(ascending=False).index)[:n][::-1] * 100
    names = [f"{LABELS[f]}: {value_text(f, row[f])}" for f in s.index]
    fig = go.Figure(go.Bar(
        x=s.values, y=names, orientation="h",
        marker_color=[RED if v > 0 else GREEN for v in s.values],
        text=[f"{v:+.1f}" for v in s.values], textposition="outside",
        hovertemplate="%{y}<br>Effect: %{x:+.1f} points<extra></extra>"))
    fig.update_layout(title=dict(text=title, font=dict(size=16, color=NAVY)), height=80 + 38 * len(s),
                      margin=dict(l=10, r=40, t=50, b=40), plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="Effect on the chance of missing a payment (points)",
                                 range=[min(s.min(), 0) * 1.3 - 0.5, max(s.max(), 0) * 1.3 + 0.5],
                                 zeroline=True, zerolinecolor="#94a3b8", gridcolor="#eef2f7"))
    return fig


# ---------- step-by-step journey (SHAP waterfall) ----------
with tab_journey:
    st.markdown("#### From an average customer to this customer")
    st.write("Start from an average customer at the top. Each bar shows how one detail of this "
             "customer moved the risk **up (red)** or **down (green)**, until we reach the final result.")
    top = list(shap_v.abs().nlargest(7).index)
    rest = shap_v.drop(top).sum()
    labels = ["<b>Average customer</b>"] + [f"{LABELS[f]}: {value_text(f, row[f])}" for f in top] \
        + ["All other details", "<b>This customer</b>"]
    vals = [base * 100] + list(shap_v[top] * 100) + [rest * 100, 0]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=vals,
        measure=["absolute"] + ["relative"] * (len(top) + 1) + ["total"],
        text=[f"{base:.0%}"] + [f"{v:+.1f}" for v in vals[1:-1]] + [f"{p:.0%}"],
        textposition="outside",
        increasing={"marker": {"color": RED}}, decreasing={"marker": {"color": GREEN}},
        totals={"marker": {"color": NAVY}}, connector={"line": {"color": "#cbd5e1"}},
        hovertemplate="%{y}<br>%{text}<extra></extra>"))
    hi = max(base, p) * 100 + max(shap_v.clip(lower=0).sum() * 100, 0)
    fig.update_layout(height=520, margin=dict(l=10, r=30, t=10, b=10), plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(autorange="reversed"),
                      xaxis=dict(title="Chance of missing the payment (%)", gridcolor="#eef2f7",
                                 range=[0, min(100, hi * 1.15 + 5)]))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.plotly_chart(bar_chart(shap_v, "All main reasons (SHAP)"), width="stretch",
                    config={"displayModeBar": False})

# ---------- second opinion (LIME) ----------
with tab_second:
    st.markdown("#### Do two different methods give the same reasons?")
    st.write("To double-check the reasons, we used a **second, independent method (LIME)**. It looks at "
             "many slightly different versions of this customer and sees how the result changes.")

    agree = {3: ("Strong agreement", GREEN), 2: ("Good agreement", GREEN),
             1: ("Partial agreement", AMBER), 0: ("Low agreement", RED)}[len(shared)]
    r2 = R["lime_r2"]
    if r2 >= 0.5:
        fit = ("Second opinion is reliable", GREEN, "LIME's simple model copies the main tool well for this customer.")
    elif r2 >= 0.2:
        fit = ("Second opinion is fairly reliable", AMBER,
               "LIME's simple model only partly copies the main tool here, so treat it as a rough guide.")
    else:
        fit = ("Use the second opinion with caution", RED,
               "LIME's simple model does not copy the main tool well for this customer. Trust the main reasons more.")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown(f'<div class="card"><span class="badge" style="background:{agree[1]}">{agree[0]}</span>'
                    f'<p>Both methods share <b>{len(shared)} of their top 3</b> reasons'
                    f'{": " + ", ".join(LABELS[f] for f in shared) if shared else ""}.'
                    + (f" They agree on the direction (up or down) for <b>{direction:.0%}</b> of these."
                       if shared else "") + '</p></div>', unsafe_allow_html=True)
    with g2:
        st.markdown(f'<div class="card"><span class="badge" style="background:{fit[1]}">{fit[0]}</span>'
                    f'<p>{fit[2]} (match score: {max(r2, 0):.0%})</p></div>', unsafe_allow_html=True)
    st.write("")

    union = list(dict.fromkeys(top_shap + top_lime))
    arrow = lambda v: "🔺 raises risk" if v > 0 else "🔻 lowers risk"
    table = pd.DataFrame({
        "Detail": [f"{LABELS[f]}: {value_text(f, row[f])}" for f in union],
        "Main method (SHAP)": [arrow(shap_v[f]) + (" ⭐" if f in top_shap else "") for f in union],
        "Second opinion (LIME)": [arrow(lime_w[f]) + (" ⭐" if f in top_lime else "") for f in union],
        "Same top-3?": ["✅ Yes" if f in shared else "—" for f in union]})
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("⭐ = one of that method's top 3 reasons.")

    c1, c2 = st.columns(2)
    c1.plotly_chart(bar_chart(shap_v, "Main method (SHAP)", n=8), width="stretch", config={"displayModeBar": False})
    c2.plotly_chart(bar_chart(lime_w, "Second opinion (LIME)", n=8), width="stretch", config={"displayModeBar": False})

# ---------- what if? ----------
with tab_whatif:
    st.markdown("#### How would the result change for a similar customer?")
    st.write("We changed **one thing** at a time and asked the tool again. This helps to see which "
             "details matter most.")
    scenarios = []
    s = x.copy(); s["PAY_0"] = clip("PAY_0", -1); s["PAY_AMT1"] = clip("PAY_AMT1", max(row["BILL_AMT1"], 0))
    scenarios.append(("✅ …had paid the full September bill", s))
    s = x.copy(); s["LIMIT_BAL"] = clip("LIMIT_BAL", row["LIMIT_BAL"] + 100000)
    scenarios.append(("💳 …had a credit limit NT$ 100,000 higher", s))
    s = x.copy(); s["PAY_0"] = clip("PAY_0", max(row["PAY_0"], 0) + 2); s["PAY_AMT1"] = 0
    scenarios.append(("⚠️ …had paid nothing in September (2 months late)", s))
    cols = st.columns(3)
    for col, (title, sx) in zip(cols, scenarios):
        q = predict(sx)
        diff = (q - p) * 100
        c = RED if diff > 0.5 else GREEN if diff < -0.5 else "#64748b"
        col.markdown(f'<div class="whatif"><div class="small">A similar customer who</div>'
                     f'<p style="font-weight:600;margin:.3rem 0 .6rem 0">{title}</p>'
                     f'<div class="big" style="color:{c}">{q:.0%}</div>'
                     f'<div class="small">{diff:+.1f} points compared with now ({p:.0%})</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.caption("These are the tool's estimates for imaginary customers, not promises. Past payments "
               "cannot be changed; the examples only show how sensitive the tool is to each detail.")

# ---------- how to read ----------
with tab_help:
    st.markdown("#### A short guide for everyone")
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("""
**🎯 What is the “chance of missing the payment”?**

It is the tool's estimate, from 0% to 100%, that this customer will not pay next month's bill.
The tool learned it by studying 30,000 past customers.

**🔍 How are the reasons found? (SHAP)**

Think of a group dinner where everyone shares the bill fairly. SHAP shares out the
*difference* between an average customer and this customer among all the details,
so that the pieces add up **exactly** to the final result.
""")
    with h2:
        st.markdown("""
**🤝 What is the second opinion? (LIME)**

LIME makes many small changes to the customer (like slightly different bills) and watches how the
tool reacts. It then draws a simple “rule of thumb” that copies the tool near this customer.

**✅ When can I trust the reasons?**

When **both methods agree** and LIME's **match score** is high. If they disagree, the
customer may be unusual, and the reasons should be read with care.
""")
    st.warning("**Please keep in mind:** the reasons show *how the tool thinks*, not what really causes "
               "missed payments. The tool learned from customers in Taiwan in 2005 and may not fit other "
               "places or today. Details that move together (like monthly bills) can share credit. Gender "
               "is one of the inputs, so a real lender should check the tool for fairness and never use "
               "it as the only basis for a decision.", icon="⚠️")

# ---------- technical ----------
with tab_tech:
    st.markdown(f"**Model:** {model_name} · **Output explained by both methods:** "
                f"predicted probability of default (class 1), **probability scale (0–1)**")
    reconstructed = base + shap_v.sum()
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("##### LIME diagnostics")
        st.table(pd.DataFrame({"Value": [f"{R['lime_r2']:.4f}", f"{p:.4f}", f"{R['lime_local']:.4f}"]},
                              index=["Local weighted fidelity R²", "Black-box prediction",
                                     "Local surrogate prediction"]))
    with d2:
        st.markdown("##### SHAP diagnostics")
        st.table(pd.DataFrame({"Value": [f"{base:.4f}", f"{shap_v.sum():+.4f}", f"{reconstructed:.4f}",
                                         f"{p:.4f}", f"{abs(reconstructed - p):.2e}"]},
                              index=["Baseline (expected value)", "Sum of SHAP values",
                                     "Reconstructed output", "Model output",
                                     "Absolute reconstruction error"]))
    st.markdown("##### Agreement")
    st.table(pd.DataFrame({"LIME top-3": top_lime, "SHAP top-3": top_shap}, index=["1", "2", "3"]))
    st.write(f"Top-3 agreement = **{len(shared) / 3:.2f}** · Directional agreement = "
             f"**{'n/a' if np.isnan(direction) else f'{direction:.2f}'}**")
    w1, w2 = st.columns(2)
    with w1:
        st.markdown("##### SHAP waterfall")
        fig = plt.figure()
        shap.plots.waterfall(R["sv"][0], show=False)
        st.pyplot(fig)
    with w2:
        st.markdown("##### LIME explanation (raw rules)")
        st.pyplot(R["exp"].as_pyplot_figure())

# =====================================================================
# Download a summary
# =====================================================================
st.write("")
report = [f"CREDIT RISK SUMMARY", f"Assessment: {level}", f"Chance of missing next payment: {p:.1%}",
          f"Average customer: {base:.1%}", "", "Customer details:"]
report += [f"  - {LABELS[f]}: {value_text(f, row[f])}" for f in features]
report += ["", "Main reasons (SHAP, percentage points):"]
report += [f"  - {LABELS[f]}: {shap_v[f] * 100:+.1f}" for f in shap_v.abs().nlargest(5).index]
report += ["", f"LIME vs SHAP top-3 agreement: {len(shared)}/3", f"LIME match score (R²): {R['lime_r2']:.2f}",
           "", "Note: this is a model estimate, not a final credit decision."]
st.download_button("⬇️  Download this summary", "\n".join(report), file_name="credit_risk_summary.txt",
                   width="stretch")

st.markdown('<div class="footer">Built for Machine Learning Project 2 · Data: UCI Default of Credit Card '
            'Clients · Explanations: SHAP and LIME</div>', unsafe_allow_html=True)
