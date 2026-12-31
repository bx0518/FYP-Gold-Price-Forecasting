# 🟡 Gold Price Forecasting Dashboard

My Final Year Project (UTAR, Information Systems Engineering): exploring next-day gold price forecasting with multivariate neural networks, using related market data (crude oil, S&P 500 and the US Dollar Index) as extra inputs. The repository contains the model-training notebooks and a Streamlit dashboard.

**Main finding:** the saved model does not beat the simple guess that tomorrow's price equals today's close. See [Results](#-results).

**Status (31 December 2026):** the dashboard does not run with a fresh install of the latest packages. See [Known issues](#known-issues).

---

## 📊 Project Overview

The project explores whether a neural network can forecast the next day's gold price from the previous 30 trading days of gold prices and volume plus one or more related market indicators.

- **Data:** daily Yahoo Finance data for gold futures (`GC=F`), 31 August 2005 to 30 August 2024 (4,779 trading days).
- **Extra inputs:** one notebook each for crude oil, the S&P 500 and the US Dollar Index, and one with all three.
- **Models:** each notebook trains two LSTMs, a 1D CNN and a CNN-LSTM. The first 80% of the data is for training and the last 20% for testing.
- **Target:** the notebooks were meant to predict the next day's **Close**, but the code uses the first column, so the models were trained to predict the next day's **Open**.

The dashboard uses the first LSTM ("LSTM-1") from the US Dollar Index notebook. It is written to:

- Show gold prices for the latest 30 trading days
- Give a next-day prediction from the saved model (labelled as the Close, although the model was trained on the Open)
- Show historical data for gold, the S&P 500, crude oil and the US Dollar Index

---

## 📈 Results

### Saved model compared with a simple guess

The guess uses the latest known close as the forecast. Errors are in US dollars over the same 926 trading days, 28 December 2020 to 30 August 2024. Lower is better.

| Forecast | Next Close RMSE | Next Close MAE | Next Open RMSE | Next Open MAE |
|---|---:|---:|---:|---:|
| **Guess: the latest close** | **17.85** | **13.12** | **9.43** | **6.32** |
| Saved model, scaled as in the notebook (uses test data) | 18.43 | 13.75 | 10.48 | 7.59 |
| Saved model, scaled with training data only | 22.03 | 16.10 | 15.90 | 11.44 |

The third row is the fair test of the saved model, because the notebook's scaling uses prices from the test period that would not be known in advance. The guess has the lowest error in every column.

These figures were calculated on 31 December 2026 from `lstm_model.h5` and `gold_price_usd.csv`, by rebuilding the network and loading the saved weights. The model was not retrained.

### Errors recorded in the notebooks

These are the next **Open** RMSE values, in US dollars, saved in the notebook outputs. All of them use the test-set scaling described above, so they are likely to look better than a fair test would. Even so, none beats the guess, which scores 9.43 on the same days.

| Extra input | LSTM-1 | LSTM-2 | CNN | CNN-LSTM |
|---|---:|---:|---:|---:|
| US Dollar Index | 10.48 | 33.17 | 18.67 | 14.91 |
| Crude oil | 12.24 | 23.53 | 18.62 | 16.97 |
| S&P 500 | 12.70 | 22.05 | 20.04 | 19.03 |
| All three | 14.56 | 26.06 | 23.70 | 20.24 |

---

## ⚠️ Limitations

Treat the predictions as a learning exercise, not as financial advice.

### Model and evaluation

- **Wrong target:** all four notebooks train on the next Open instead of the next Close.
- **Data leakage:** all four notebooks fit a second scaler on the test set, so the test inputs and predictions use the minimum and maximum of the test period.
- **Different scaling in the dashboard:** the dashboard refits the scaler on the 30 days it displays, which matches neither the training nor the evaluation in the notebooks.
- **Shifted charts:** the prediction charts in the notebooks plot each value 30 trading days too early. The error figures are not affected.
- **One split, one run:** the results come from a single train/test split and one training run per model, with no fixed random seed.

### Known issues

Checked on 31 December 2026 with a fresh install of `requirements.txt` on Python 3.13:

- The dependencies are not version-pinned, and the installed TensorFlow 2.22.1 fails to import with NumPy 2.6.0.
- With a compatible NumPy (2.5.5), `lstm_model.h5` still fails to load in Keras 3.16.0.
- The dashboard's merge of gold and US Dollar Index data fails with the default column layout of yfinance 1.9.0. This was tested with sample data in that layout, not with a live download.
- The dashboard needs live data from Yahoo Finance, so it depends on that service being available.

---

## ✅ To Do

- [x] Compare the saved model with a naive baseline
- [ ] Train on the next Close instead of the next Open
- [ ] Fit the scaler on the training data only, and use that same scaler in the dashboard
- [ ] Retrain all the models and update the results above
- [ ] Correct the dates on the notebook prediction charts
- [ ] Re-save the model in a format that current Keras can load
- [ ] Pin the dependency versions
- [ ] Update the dashboard for the current yfinance column layout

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
├── lstm_model.h5         # Saved LSTM-1 model (US Dollar Index), used by the dashboard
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
