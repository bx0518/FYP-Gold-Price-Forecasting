# Results: next-day gold Close

**None of the 16 models beats the baseline**, which predicts that the next Close equals the latest known Close.

All rows use the same 926 test days, 2020-12-28 to 2024-08-30. The scaler and models use training data only. The test rows start on 2020-11-12, but the first 30 are only used as input. Each model was trained once, for 100 epochs, with seed 42.

| Extra inputs | Model | RMSE ($) | MAE ($) | MAPE (%) | RMSE vs baseline |
|---|---|---|---|---|---|
| none | **Baseline: previous Close** | **17.85** | **13.12** | **0.68** | |
| USD Index | LSTM - 1 | 68.81 | 62.20 | 3.15 | +285% |
| USD Index | LSTM - 2 | 113.20 | 104.42 | 5.30 | +534% |
| USD Index | CNN | 32.56 | 26.19 | 1.35 | +82% |
| USD Index | CNN-LSTM | 27.76 | 20.57 | 1.03 | +55% |
| Crude Oil | LSTM - 1 | 48.31 | 42.81 | 2.18 | +171% |
| Crude Oil | LSTM - 2 | 95.90 | 87.52 | 4.43 | +437% |
| Crude Oil | CNN | 28.03 | 22.08 | 1.14 | +57% |
| Crude Oil | CNN-LSTM | 33.22 | 23.83 | 1.18 | +86% |
| S&P 500 | LSTM - 1 | 88.24 | 79.68 | 4.02 | +394% |
| S&P 500 | LSTM - 2 | 134.44 | 124.90 | 6.34 | +653% |
| S&P 500 | CNN | 34.21 | 27.80 | 1.43 | +92% |
| S&P 500 | CNN-LSTM | 97.08 | 86.09 | 4.33 | +444% |
| All three | LSTM - 1 | 100.88 | 93.39 | 4.74 | +465% |
| All three | LSTM - 2 | 164.34 | 153.76 | 7.82 | +821% |
| All three | CNN | 50.20 | 42.96 | 2.19 | +181% |
| All three | CNN-LSTM | 69.97 | 57.62 | 2.86 | +292% |

## How much depends on the random seed

Four of the setups were trained again with other seeds. The scores move a lot, so the ranking between the models is not reliable. Every run was still worse than the baseline's 17.85.

| Extra inputs | Model | RMSE with seed 42 ($) | RMSE with other seeds ($) |
|---|---|---|---|
| USD Index | LSTM - 1 | 68.81 | 51.55, 51.81 |
| USD Index | CNN | 32.56 | 38.61, 43.77, 79.63 |
| USD Index | CNN-LSTM | 27.76 | 58.80, 88.17 |
| Crude Oil | CNN | 28.03 | 40.42, 44.85, 32.23 |

These extra runs used a separate script that is not in the repository. It has the same data preparation, layers and training settings as the notebooks.

## Notes

- Measured: the models checked for bias predict too low on average. The LSTM - 1 model with the USD Index is $62 too low on average.
- Guess, not tested: the models learn price levels, so they struggle when gold trades near or above the highest price in the training data ($2,051.50 Close). About 15% of the test days are above it. Predicting the daily change instead of the price may help.
- Earlier scores in these notebooks are not comparable, because they measured the next Open and scaled the test set with its own minimum and maximum.
- `lstm_close_model.keras` and `scaler_close.pkl` hold the LSTM - 1 model from the USD Index notebook. It is less accurate than the baseline and the dashboard does not use it.
- Run with Python 3.13, TensorFlow 2.22.1, Keras 3.16.0, NumPy 2.3.5, pandas 3.1.2 and scikit-learn 1.10.0.
