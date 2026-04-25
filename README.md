# 📱 Mobile Price Prediction - End-to-End MLOps Pipeline

This repository hosts a comprehensive Python-based MLOps pipeline designed to predict mobile phone prices based on hardware specifications and brand metadata. It covers the entire lifecycle of a production-grade machine learning system: AutoML search, experiment tracking, model serving, containerization, and CI/CD.

---

## 🚀 1. Project Goal

The dataset includes mobile specifications such as:
- RAM
- Battery Capacity
- Display Size
- Inbuilt Memory
- Android Version
- Ratings & Scores

### Objective:
- Build and evaluate multiple ML models
- Track experiments using MLflow
- Optimize models using Optuna
- Deploy the best model via Streamlit UI

---

## 🏗️ 2. Architecture Overview

### 🔍 A. AutoML Search (Optuna)
- Implemented in `automl_search.py`
- Performs Bayesian hyperparameter optimization
- Minimizes RMSE on validation data

---

### 📊 B. Training & Experiment Tracking (MLflow)
- Implemented in `mlflow_pipeline.py`
- Tracks:
  - Model parameters
  - Metrics (R², RMSE, MSE)
  - Serialized models (scaler + trained model)
- Enables reproducibility and comparison

---

### 🌐 C. Model Serving (Streamlit)
- Implemented in `serve/app.py`
- Features:
  - Interactive UI for input (sliders, dropdowns)
  - Real-time predictions
  - Plotly visualizations (RAM vs Price, Battery vs Price)
- Loads:
  - `model.pkl`
  - `scaler.pkl`
  - `features.pkl`

---

### 🐳 D. Containerization (Docker)
- Defined in `Dockerfile` and `docker-compose.yml`
- Uses `python:3.10-slim`
- Ensures cross-platform compatibility
- Exposes Streamlit app securely

---

## 📈 3. Models & Performance

| Model              | R² Score | RMSE  |
|-------------------|---------|-------|
| Random Forest ✅  | 0.8770  | 10531 |
| XGBoost           | 0.8688  | 10877 |
| Gradient Boosting | 0.8650  | 11030 |
| Decision Tree     | 0.7889  | 13795 |
| Linear Regression | 0.5532  | 20070 |

### 🏆 Best Model:
**Random Forest** — handles non-linear relationships effectively and performs best overall.

---

## ⚙️ 4. CI/CD (GitHub Actions)

### 🔁 Continuous Integration (`ci.yml`)
- Runs on push / pull request
- Steps:
  - Setup Python environment
  - Lint code using `flake8`
  - Run tests using `pytest`
  - Build Docker image

---

### 🚀 Continuous Deployment (`cd.yml`)
- Triggered via Git tags
- Steps:
  - Authenticate with cloud (e.g., Azure)
  - Pull Docker image
  - Deploy container
  - Expose live Streamlit app

---

## 🧪 5. Run Locally

### 🅰️ Setup Environment
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
