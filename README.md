# Lahore Weather AI — RNN vs LSTM

**Will tomorrow in Lahore be warmer than today?** Two recurrent models trained
from scratch on 11 years of self-collected weather data answer it — and the
LSTM wins.

![Loss curves](fig_loss_curves.png)

## Results (574 sealed test days, 2024–2025)

| Model | Test accuracy | F1 |
|---|---|---|
| Majority baseline | 53.1% | — |
| RNN (30 days) | 60.1% | 0.518 |
| **LSTM (30 days)** | **63.8%** | **0.591** |

- LSTM ahead at every history length (7/15/30/60 days); 60 days does not rescue the RNN.
- Biggest LSTM edge in winter (+9.1 points), where the RNN falls below baseline.
- RNN best epoch 1 vs LSTM best epoch 12 — vanishing gradient, live in the curves.

## Dataset (self-collected)
Daily Lahore weather 2015-01-01 to 2025-12-31, 4,018 rows, 9 features,
collected via the Open-Meteo archive API in the notebook. Zero missing values.
Chronological split 70/15/15 — no shuffling, no future leakage.

## Files
- `lahore_weather_rnn_vs_lstm.ipynb` — full pipeline: collect, prepare, train, analyse
- `lahore_weather_2015_2025.csv` — dataset
- `rnn_final.keras` / `lstm_final.keras` — trained weights
- `lstm_weights.json` — browser demo weights
- `fig_loss_curves.png`, `fig_confusion.png` — figures

## Author
Muhammad Kaif (SU92-BSCSM-F23-690), BSCS-F23-6A, Superior University
Deep Learning Assignment 3 — Project Part (B)
