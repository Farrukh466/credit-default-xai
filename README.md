# Credit Card Default Prediction with LIME and SHAP

**App link:** <paste Streamlit link>
**Team:** <names>

## Files
- `Project2_Credit_XAI.ipynb`: EDA, models, tuning, LIME/SHAP evaluation
- `app.py`: Streamlit app (loads saved artifacts, does not retrain)
- `artifacts/`: saved model, LIME explainer, SHAP explainer, feature ranges
- `experiments/`: cross-validation results, test results, explanation results, seed stability
- `requirements.txt`: library versions

## Dataset
UCI Default of Credit Card Clients: 30,000 clients, 23 features, target = default next month.

## How to reproduce
1. Open the notebook in Google Colab and run all cells. This creates `artifacts/`, `experiments/` and `requirements.txt`.
2. Run the app locally:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Deployment
Streamlit Community Cloud, main file `app.py`. Set the Python version to the one printed by the notebook.

## AI tools
<declaration>
