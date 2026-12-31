# 🟡 Gold Price Forecasting Dashboard

My Final Year Project (UTAR, Information Systems Engineering): exploring next-day gold price forecasting with a multivariate LSTM model, using related market data (crude oil, S&P 500 and the US Dollar Index) as extra inputs. The repository contains the model-training notebooks and an interactive Streamlit dashboard.

---

## 📊 Project Overview

The project explores whether an LSTM (Long Short-Term Memory) neural network can forecast the next day's gold closing price from recent price history plus one or more related market indicators. Separate models were trained with crude oil, the S&P 500, the US Dollar Index, and all three together.

The dashboard lets users:

- View gold prices for the latest 30 trading days
- Get a prediction of the next day's opening price from the trained model (gold price + US Dollar Index inputs)
- Browse historical data for gold, the S&P 500, crude oil and the US Dollar Index

---

## ⚠️ Limitations

- Forecast accuracy was limited. Treat the predictions as a learning exercise, not as financial advice.
- The model has not yet been compared with a naive baseline (tomorrow's price = today's price). For daily prices, that baseline is hard to beat, so this comparison is planned.
- The dashboard downloads live market data from Yahoo Finance (yfinance), so it depends on that service being available.
- The dashboard's model predicts the next day's **opening** price, because the training notebook used Open as the target.

---

## 🗂️ Repository Structure

```bash
FYP-Gold-Price-Forecasting/
│
├── ModelTraining/
│   ├── FYP2 - Retrieve Dataset.ipynb          # Downloads and prepares the datasets
│   ├── FYP2 - Multivariate - Crude Oil.ipynb
│   ├── FYP2 - Multivariate - S&P500.ipynb
│   ├── FYP2 - Multivariate - USD Index.ipynb
│   ├── FYP2 - Multivariate - 3 Index.ipynb
│   ├── gold_price_crude_oil.csv
│   ├── gold_price_sp500.csv
│   ├── gold_price_usd.csv
│   └── gold_price_three.csv
│
├── dashboard.py          # Streamlit dashboard app
├── lstm_model.keras      # Trained LSTM model used by the dashboard
├── lstm_model.h5         # Original save of the same weights (does not load in current Keras)
├── scaler.pkl            # Data scaler for preprocessing
├── requirements.txt      # Pinned Python dependencies
└── README.md
```

---

## 🔧 Run Locally

Requires Python 3.12 or 3.13.

1. Clone the repository

```bash
git clone https://github.com/bx0518/FYP-Gold-Price-Forecasting.git
cd FYP-Gold-Price-Forecasting
```

2. Create a virtual environment and install the dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3. Run the Streamlit app

```bash
streamlit run dashboard.py
```
