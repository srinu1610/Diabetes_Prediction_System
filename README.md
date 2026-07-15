🔗 **Live demo:** https://diabetespredictionsystem-iz95fxkjxsuxrzh7jgc2lz.streamlit.app/
# 🩺 Diabetes Risk Predictor

An interactive machine learning web app that predicts a patient's diabetes risk from 15 clinical and lifestyle features, and explains *why* the model made that prediction using SHAP.

Built with **XGBoost** for the model and **Streamlit** for the interface.

## Features

- **Patient lookup** — select any patient from the dataset or search by Patient ID
- **Prediction report** — risk gauge, verdict (Diabetic / Non-Diabetic), and estimated probability
- **Explainability** — SHAP-based breakdown of which factors pushed risk up or down for that specific patient
- **Population comparison** — see how a patient's key metrics compare to the average diabetic vs. non-diabetic patient
- **What-if simulator** — adjust a patient's modifiable factors (BMI, glucose, activity, etc.) with sliders and see the projected risk change in real time

## Project structure

```
.
├── app.py                      # Streamlit application
├── ModelTraining.ipynb          # EDA, model comparison, and training notebook
├── best_model_top15.json        # Trained XGBoost model (native format)
├── diabetes_dataset.csv         # Raw dataset (all features)
├── diabetes_patients.csv        # Processed dataset used by the app (top 15 features)
├── Diabetes_Report.xlsx         # Supplementary report
└── requirements.txt
```

## Model

Several algorithms were compared in `ModelTraining.ipynb` (Logistic Regression, Decision Tree, Random Forest, SVC, Gradient Boosting, XGBoost, LightGBM, KNN, AdaBoost). **XGBoost** performed best and was selected as the final model, trained on the top 15 features (by mutual information score) out of the full feature set.

The model is saved in XGBoost's native JSON format rather than pickle, so it loads reliably across different xgboost versions.

## Getting started

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Disclaimer

This tool is for educational and analytical demonstration purposes only. It is **not** a substitute for professional medical diagnosis or advice.
