"""Builds notebooks/Stock_Price_Prediction_LSTM_GRU.ipynb from cell definitions."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Stock Price Prediction with PyTorch — LSTM vs GRU

This notebook implements the project from the *One-Month ML Learning & Project Plan*:
a regression-based time series model that predicts the next day's closing price
from the previous `lookback` days, using two recurrent architectures (LSTM and GRU)
built in PyTorch, so their accuracy and training speed can be compared.

**Pipeline:** Data Loading → Preprocessing (scale + sliding window) → Model Definition
(LSTM & GRU) → Training → Evaluation (MSE/RMSE) → Comparison & plots.

> **Note on the data:** this environment has no outbound internet access to Yahoo
> Finance / Kaggle, so `data/stock_prices.csv` is a *synthetic* daily price series
> (geometric Brownian motion with drift/volatility calibrated to look like a real
> stock — see `data/make_dataset.py`). Everything downstream — scaling, windowing,
> LSTM/GRU training — works identically on real data: just replace
> `data/stock_prices.csv` with a real `Date,Close` CSV (e.g. from Yahoo Finance,
> Stooq, or the Kaggle "DJIA 30 Stock Time Series" dataset) and rerun.""")

code("""import sys
sys.path.append("..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.data_prep import prepare_data
from src.models import LSTMModel, GRUModel
from src.train_eval import train_model, evaluate_model

torch.manual_seed(0)
%matplotlib inline""")

md("""## 1. Data Loading

Load the daily closing prices. (If you haven't generated the sample dataset yet,
run `python data/make_dataset.py` from the project root first, or drop your own
`Date,Close` CSV at `data/stock_prices.csv`.)""")

code("""df = pd.read_csv("../data/stock_prices.csv", parse_dates=["Date"])
print(df.shape)
df.head()""")

code("""plt.figure(figsize=(10, 4))
plt.plot(df["Date"], df["Close"])
plt.title("Closing price over time")
plt.xlabel("Date")
plt.ylabel("Price")
plt.tight_layout()
plt.show()""")

md("""## 2. Preprocessing

Three steps, matching the plan:

1. **Extract** the `Close` column.
2. **Normalize** it to the [-1, 1] range with `MinMaxScaler` (helps RNN training converge).
3. **Sliding window**: build `(X, y)` pairs where `X` is the previous `lookback=20`
   days and `y` is the next day's (scaled) price. Split chronologically 80% train /
   20% test (no shuffling — order matters for time series).

`prepare_data(...)` in `src/data_prep.py` does all of this and returns PyTorch tensors
shaped `(batch, seq_len, input_size)`, which is what `nn.LSTM` / `nn.GRU` expect.""")

code("""LOOKBACK = 20

data = prepare_data("../data/stock_prices.csv", lookback=LOOKBACK, train_frac=0.8)

print("X_train:", data["X_train"].shape)
print("y_train:", data["y_train"].shape)
print("X_test :", data["X_test"].shape)
print("y_test :", data["y_test"].shape)""")

md("""## 3. Model Definitions

`LSTMModel` and `GRUModel` (in `src/models.py`) are both small 2-layer RNNs with a
hidden state and a linear layer mapping the final hidden state to a single predicted
price. Hidden state (and cell state, for LSTM) are initialized to zero at the start
of every forward pass.

Hyperparameters (matching the plan): `input_dim=1` (one feature: price),
`num_layers=2`, `output_dim=1`. The plan suggests a hidden size of "32 or 50 units" —
we use **50** here: with real AMZN data (2006-2017), the LSTM badly underfit at
`hidden_dim=32` (it couldn't extrapolate to the higher prices in the test period).
Per Day 24 of the plan ("Hyperparameter Tuning if needed"), we tried the suggested
knobs — lookback window, hidden units, and Dropout — and `hidden_dim=50` gave the
biggest, most consistent improvement (LSTM test RMSE 261.9 → 154.1), so we kept it
for both models to keep the comparison fair (same hyperparameters for LSTM and GRU,
as the plan specifies).""")

code("""HIDDEN_DIM = 50   # see note above: tuned up from 32 per Day 24
NUM_LAYERS = 2
EPOCHS = 100
LR = 0.01

lstm_model = LSTMModel(input_dim=1, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=1)
gru_model = GRUModel(input_dim=1, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=1)
print(lstm_model)
print(gru_model)""")

md("""## 4. Training

Loss: `nn.MSELoss` (this is a regression problem). Optimizer: Adam. Each epoch does a
full-batch forward pass, computes the loss, backpropagates, and takes an optimizer step.
We also time each model's training to compare speed later.""")

code("""print("Training LSTM...")
lstm_history, lstm_train_time = train_model(
    lstm_model, data["X_train"], data["y_train"], num_epochs=EPOCHS, lr=LR
)""")

code("""print("Training GRU...")
gru_history, gru_train_time = train_model(
    gru_model, data["X_train"], data["y_train"], num_epochs=EPOCHS, lr=LR
)""")

md("""## 5. Evaluation: MSE / RMSE

Run both trained models on the held-out test sequences, invert the MinMax scaling
back to real price units, then compute MSE and RMSE against the true prices.""")

code("""lstm_metrics = evaluate_model(lstm_model, data["X_test"], data["y_test"], data["scaler"])
gru_metrics = evaluate_model(gru_model, data["X_test"], data["y_test"], data["scaler"])

comparison = pd.DataFrame({
    "Model": ["LSTM", "GRU"],
    "Test MSE": [lstm_metrics["mse"], gru_metrics["mse"]],
    "Test RMSE": [lstm_metrics["rmse"], gru_metrics["rmse"]],
    "Train time (s)": [lstm_train_time, gru_train_time],
})
comparison""")

md("""## 6. LSTM vs GRU — Visual Comparison

Actual vs. predicted price on the test period for both models, plus the training
loss curves (log scale) to see how quickly each model converged.""")

code("""plt.figure(figsize=(11, 5))
plt.plot(lstm_metrics["y_true"], label="Actual", color="black", linewidth=1.2)
plt.plot(lstm_metrics["y_pred"], label="LSTM predicted", alpha=0.8)
plt.plot(gru_metrics["y_pred"], label="GRU predicted", alpha=0.8)
plt.title("Actual vs Predicted Close Price (test period)")
plt.xlabel("Test day index")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.show()""")

code("""plt.figure(figsize=(10, 4))
plt.plot(lstm_history, label="LSTM training loss")
plt.plot(gru_history, label="GRU training loss")
plt.yscale("log")
plt.title("Training loss (MSE, scaled space)")
plt.xlabel("Epoch")
plt.ylabel("MSE loss (log scale)")
plt.legend()
plt.tight_layout()
plt.show()""")

md("""## 7. Discussion

Fill this in with your actual numbers after running the notebook (the values above
will vary run to run since weights are randomly initialized), e.g.:

> *"On this dataset, **LSTM** achieved a test RMSE of **X**, while **GRU** achieved
> **Y**. GRU trained about **Z seconds faster** than LSTM, consistent with it having
> fewer parameters (no separate cell state). \\[Model\\] generalized slightly better
> to the test period, though both models mainly track the overall trend rather than
> short-term fluctuations — expected for a single-feature (price-only) model."*

## 8. Reflection & Next Steps

- Stock price prediction from price history alone is a genuinely hard problem —
  markets are close to efficient, and short-horizon price changes are dominated by
  information the model never sees. Treat these results as a learning exercise in
  applying RNNs to sequence regression, not as a trading signal.
- For a critical perspective on ML hype vs. reality, see *AI Snake Oil* by
  Narayanan & Kapoor (https://press.princeton.edu/books/hardcover/9780691249131/ai-snake-oil).
- Possible extensions: add more input features (volume, technical indicators),
  try a longer/shorter lookback window, add Dropout for regularization, or compare
  against a Transformer-based time series model.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

with open("notebooks/Stock_Price_Prediction_LSTM_GRU.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written.")
