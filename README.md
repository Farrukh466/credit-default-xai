# Credit Card Default Prediction with LIME and SHAP

A machine learning web app that predicts whether a credit card customer will default on next month's payment and explains each prediction with LIME and SHAP.

**Live app:** https://credit-default-xai-fshgjpurmvs4kdfq4doepf.streamlit.app
**Repository:** https://github.com/Farrukh466/credit-default-xai

**Team:** Syed Anas Ali (36384), Farrukh Niaz (36388) – MS Artificial Intelligence, IBA Karachi

## Repository contents

| Path | Description |
|---|---|
| `Project2_Credit_XAI.ipynb` | Full workflow: data loading, EDA, cleaning, train/test split, model tuning, test evaluation, LIME and SHAP evaluation on 30 test observations, case analysis, seed stability check, saving artifacts |
| `app.py` | Streamlit application. Loads the saved model and explainers; it never retrains the model |
| `.streamlit/config.toml` | App theme |
| `requirements.txt` | Python dependencies with exact versions |
| `artifacts/model.joblib` | Final tuned Random Forest model |
| `artifacts/lime_explainer.dill` | Saved LIME explainer (built from the training data) |
| `artifacts/shap_explainer.dill` | Saved SHAP TreeExplainer (100 background rows, probability scale) |
| `artifacts/feature_ranges.csv` | Min / max / median of each feature, used for input validation |
| `experiments/cv_logreg.csv`, `cv_random_forest.csv`, `cv_lightgbm.csv` | Results of every hyperparameter setting tried (5-fold cross-validation) |
| `experiments/test_results.csv` | Test-set metrics of all three models |
| `experiments/explanation_results.csv` | LIME fidelity, SHAP reconstruction error and agreement for the 30 explained test observations |
| `experiments/seed_stability.csv` | LIME weights for one observation with 5 random seeds |

## Dataset

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 customers (Taiwan, 2005), 23 input features, target = default on next month's payment (22.1% positive). The notebook downloads it automatically with `ucimlrepo` (dataset id 350).

## Models and results

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| Logistic Regression (interpretable baseline) | 0.726 | 0.719 |
| **Random Forest (final model)** | **0.785** | **0.773** |
| LightGBM | 0.784 | 0.774 |

The final model was chosen by cross-validation ROC-AUC. Both LIME and SHAP explain the predicted probability of default (probability scale).

## Software

- Python 3.13
- numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, lightgbm 4.6.0, shap 0.54.1, lime 0.2.0.1, dill 0.4.1, joblib 1.6.0, matplotlib 3.10.0, streamlit 1.68.0, plotly 7.2.0

All versions are pinned in `requirements.txt`. Use the same versions, because the saved model and explainers may not load with different library versions.

## How to reproduce

### 1. Retrain the model and regenerate the results (optional)

1. Open `Project2_Credit_XAI.ipynb` in Google Colab.
2. Click **Runtime → Run all** (takes a few minutes; no GPU needed).
3. The last cell downloads `repo.zip`, which contains the new `artifacts/`, `experiments/` and `requirements.txt`.

All random steps use `random_state=42`, so a rerun gives the same model and results.

### 2. Run the app locally

```bash
git clone https://github.com/Farrukh466/credit-default-xai.git
cd credit-default-xai
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. It uses the saved files in `artifacts/`, so no training is needed.

### 3. Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Go to https://share.streamlit.io → **Create app** → select this repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose **Python 3.13**.
4. Click **Deploy**.

## Using the app

1. Choose an example customer or fill in the form (personal details, payment history, bills and payments). Inputs are checked against the ranges seen in the training data.
2. Click **Check this customer's risk** to see the predicted class, the class probabilities and the risk level.
3. Read the plain-language explanation and the tabs: main reasons (SHAP), step-by-step chart, second opinion (LIME vs SHAP), what-if, how to read the results, and technical details (LIME R², black-box and surrogate predictions, SHAP baseline, reconstructed output, absolute error, top-3 and directional agreement).

## AI tools

We used Claude (Anthropic) to help write and debug the notebook and Streamlit app code and to help with the wording of the report. All results come from our own notebook run, and both team members understand and can explain the implementation and results.
