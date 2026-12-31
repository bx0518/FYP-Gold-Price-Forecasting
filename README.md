# 🟡 Gold Price Forecasting Dashboard

My Final Year Project (UTAR, Information Systems Engineering): exploring next-day gold price forecasting with multivariate neural networks, using related market data (crude oil, S&P 500 and the US Dollar Index) as extra inputs. The repository contains the model-training notebooks and a Streamlit dashboard.

**Main finding:** none of the models beats the simple guess that tomorrow's price equals today's close. That includes the saved model and the 16 retrained models. See [Results](#-results).

**Status (31 December 2026):** the dashboard does not run with a fresh install of the latest packages. See [Known issues](#known-issues).

---

## 📊 Project Overview

The project explores whether a neural network can forecast the next day's gold price from the previous 30 trading days of gold prices and volume plus one or more related market indicators.

- **Data:** daily Yahoo Finance data for gold futures (`GC=F`), 31 August 2005 to 30 August 2024 (4,779 trading days).
- **Extra inputs:** one notebook each for crude oil, the S&P 500 and the US Dollar Index, and one with all three.
- **Models:** each notebook trains two LSTMs, a 1D CNN and a CNN-LSTM. The first 80% of the data is for training and the last 20% for testing.
- **Target:** the goal is the next day's **Close**. The original notebooks used the wrong column and trained on the next day's **Open**. The corrected notebooks in [pull request #3](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/3) train on the Close.

The dashboard uses the first LSTM ("LSTM-1") from the original US Dollar Index notebook, not a retrained model. It is written to:

- Show gold prices for the latest 30 trading days
- Give a next-day prediction from the saved model (labelled as the Close, although the model was trained on the Open)
- Show historical data for gold, the S&P 500, crude oil and the US Dollar Index

---

## 📈 Results

All figures below cover the same 926 trading days, 28 December 2020 to 30 August 2024. Errors are in US dollars, and lower is better. The guess uses the latest known close as the forecast.

### Retrained models, next Close

These models come from the corrected notebooks in [pull request #3](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/3), which predict the next Close and fit the scaler on the training data only. The guess has an RMSE of **17.85**. The table shows the RMSE of each model.

| Extra input | LSTM-1 | LSTM-2 | CNN | CNN-LSTM |
|---|---:|---:|---:|---:|
| US Dollar Index | 68.81 | 113.20 | 32.56 | 27.76 |
| Crude oil | 48.31 | 95.90 | 28.03 | 33.22 |
| S&P 500 | 88.24 | 134.44 | 34.21 | 97.08 |
| All three | 100.88 | 164.34 | 50.20 | 69.97 |

Every model has a higher error than the guess. Each was trained once, with random seed 42. Ten extra runs of four of the setups with other seeds scored between 32.23 and 88.17, so the ranking between the models is not reliable. The full table, with MAE and MAPE, is in `ModelTraining/RESULTS.md` in that pull request.

### Saved model used by the dashboard

This model was trained on the next Open, so it is compared on both prices.

| Forecast | Next Close RMSE | Next Close MAE | Next Open RMSE | Next Open MAE |
|---|---:|---:|---:|---:|
| **Guess: the latest close** | **17.85** | **13.12** | **9.43** | **6.32** |
| Saved model, scaled as in the notebook (uses test data) | 18.43 | 13.75 | 10.48 | 7.59 |
| Saved model, scaled with training data only | 22.03 | 16.10 | 15.90 | 11.44 |

The third row is the fair test of the saved model, because the notebook's scaling uses prices from the test period that would not be known in advance. The guess has the lowest error in every column.

These figures were calculated on 31 December 2026 from `lstm_model.h5` and `gold_price_usd.csv`, by rebuilding the network and loading the saved weights. The model was not retrained.

The original notebooks recorded next Open RMSE values from 10.48 to 33.17 for their 16 models, using the test-set scaling. None of those beats the guess either, which scores 9.43 on the next Open.

---

## ⚠️ Limitations

Treat the predictions as a learning exercise, not as financial advice.

### Saved model and dashboard

- **Wrong target:** the saved model was trained on the next Open instead of the next Close.
- **Data leakage:** the original notebooks fit a second scaler on the test set, so their test inputs and predictions use the minimum and maximum of the test period.
- **Different scaling in the dashboard:** the dashboard refits the scaler on the 30 days it displays, which matches neither the training nor the evaluation in the notebooks.

### Retrained models

- **Less accurate than the guess:** the lowest RMSE is 27.76, against 17.85 for the guess.
- **Sensitive to the random seed:** the same setup can score very differently from one run to the next.
- **One train/test split:** the results come from a single split. Gold closed above its highest training price on 15% of the test days, so the models had to predict prices they had not seen.

### Known issues

Checked on 31 December 2026 with a fresh install of the unpinned `requirements.txt` on Python 3.13. [Pull request #2](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/2) proposes fixes for the first three.

- The dependencies are not version-pinned, and the installed TensorFlow 2.22.1 fails to import with NumPy 2.6.0.
- With a compatible NumPy (2.5.5), `lstm_model.h5` still fails to load in Keras 3.16.0.
- The dashboard's merge of gold and US Dollar Index data fails with the default column layout of yfinance 1.9.0. This was tested with sample data in that layout, not with a live download.
- The dashboard needs live data from Yahoo Finance, so it depends on that service being available.

---

## ✅ To Do

- [x] Compare the saved model with a naive baseline
- [x] Train on the next Close instead of the next Open ([#3](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/3))
- [x] Fit the notebook scaler on the training data only ([#3](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/3))
- [x] Retrain all the models and update the results above ([#3](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/3))
- [x] Correct the dates on the notebook prediction charts ([#3](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/3))
- [ ] Get the dashboard running with current package versions ([#2](https://github.com/bx0518/FYP-Gold-Price-Forecasting/pull/2))
- [ ] Decide whether the dashboard should use a retrained model, and scale its inputs with the scaler saved with that model
- [ ] Try predicting the daily price change instead of the price level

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
├── lstm_model.h5         # Original LSTM-1 model (US Dollar Index, next Open), used by the dashboard
├── scaler.pkl            # Scaler saved with the model (fitted on the test set)
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🔧 Run Locally

These are the intended steps. The dashboard does not currently start with the latest package versions; see [Known issues](#known-issues).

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
