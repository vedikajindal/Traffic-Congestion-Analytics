# 🚦 Bangalore Traffic Analytics – Flask Web App

A Machine Learning web application that predicts road congestion levels
using real Bangalore city traffic data.

## Features
- **Linear Regression** + **Random Forest Regressor**
- Full 8 936-record dataset (no sampling)
- 80 / 20 train-test split (`random_state=42`)
- Evaluation: **R² score** and **MSE**
- Interactive prediction form with model selection
- Live dashboard with charts (Chart.js)

## Project Structure
```
traffic_flask/
├── app.py                   # Flask routes
├── data.csv                 # Real Bangalore traffic dataset
├── requirements.txt
├── models/
│   ├── __init__.py
│   └── ml_pipeline.py       # LinearRegression + RandomForest pipeline
├── templates/
│   ├── base.html
│   ├── index.html           # /  – Home
│   ├── train.html           # /train – Train models
│   ├── dashboard.html       # /dashboard – Metrics & charts
│   └── predict.html         # /predict – Prediction form
└── static/
    └── css/
        └── style.css
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python app.py

# 3. Open browser at
http://127.0.0.1:5000
```

## Usage
1. **Home** (`/`) – Overview and dataset stats
2. **Train Models** (`/train`) – Click "Train Now" to train both models
3. **Dashboard** (`/dashboard`) – View R², MSE, model comparison charts
4. **Predict** (`/predict`) – Input traffic conditions, select a model, get congestion %

## Target Variable
`Congestion Level` (0–100 %) — continuous, from the real dataset column.

## Models
| Model | Description |
|-------|-------------|
| Linear Regression | Baseline; fast and interpretable |
| Random Forest (150 trees) | Ensemble; handles non-linear patterns |
