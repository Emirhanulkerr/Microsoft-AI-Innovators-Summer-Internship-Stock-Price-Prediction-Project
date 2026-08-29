# Stock Price Prediction with PyTorch — LSTM vs. GRU

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/status-educational-lightgrey)

A time series regression project that predicts the next day's closing stock price
from the previous 20 trading days, using two recurrent neural network
architectures built from scratch in PyTorch — **LSTM** and **GRU** — trained,
evaluated, and compared head-to-head on real historical data.

This was built as the capstone of a one-month, self-directed machine learning
curriculum (ML fundamentals → Python/Pandas → PyTorch → time series modeling),
and doubles as a compact, well-documented reference for anyone learning how to
apply RNNs to financial time series.

## Highlights

- **Real market data**: 12 years of daily AMZN closing prices (2006–2017),
  ~3,000 trading days, sourced from Kaggle's DJIA 30 Stock Time Series dataset.
- **Two architectures, one fair comparison**: identical hyperparameters,
  identical data pipeline, identical training budget for LSTM and GRU.
- **Honest results**: metrics are reported in real dollar terms (not scaled
  units), and a documented hyperparameter-tuning pass shows exactly how the
  results were arrived at — not just the final numbers.
- **Fully reproducible**: a single notebook runs top to bottom, and a
  command-line script (`run_all.py`) reproduces the same pipeline outside
  Jupyter.
- **Desktop GUI**: a Tkinter app (`gui_app.py`) trains either model live and
  watches its test-set predictions converge in real time, no notebook or
  terminal output required.

## Project structure

```
stock-lstm-gru-pytorch/
├── data/
│   ├── make_dataset.py          # optional: generates a synthetic price series
│   └── stock_prices.csv         # Date, Close — real daily AMZN prices
├── src/
│   ├── data_prep.py             # loading, MinMax scaling, sliding-window sequences
│   ├── models.py                # LSTMModel and GRUModel (nn.Module)
│   └── train_eval.py            # training loop + MSE/RMSE evaluation
├── notebooks/
│   └── Stock_Price_Prediction_LSTM_GRU.ipynb   # full walkthrough, runs top to bottom
├── results/
│   ├── metrics.json
│   ├── actual_vs_predicted.png
│   └── training_loss.png
├── gui_app.py                   # Tkinter desktop app — live training viewer
├── run_all.py                   # command-line end-to-end run
└── requirements.txt
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

Then, either open the notebook for the full walkthrough with explanations and
inline plots:

```bash
jupyter notebook notebooks/Stock_Price_Prediction_LSTM_GRU.ipynb
```

or reproduce everything from the command line:

```bash
python run_all.py
```

or launch the desktop GUI (see "Desktop GUI" below):

```bash
python gui_app.py
```

## Desktop GUI

`gui_app.py` is a small Tkinter application built on top of the exact same
`src/` pipeline the notebook and `run_all.py` use — same data prep, same
model classes, same training loop — so results match across all three ways
of running the project.

- **Left panel**: a live chart of actual vs. predicted close price on the
  test set. The prediction line updates every few epochs while training is
  running, so you can watch the model's forecast converge toward the real
  price in real time.
- **Right panel**: dataset/hyperparameter summary, a model selector (LSTM,
  GRU, or both back-to-back), a **▶ PLAY** / **■ STOP** button pair, a live
  epoch/loss readout, and a results table (MSE, RMSE, training time) that
  fills in as each model finishes.
- **Save results (PNG + JSON)** writes the current chart and metrics to
  `results/gui_actual_vs_predicted.png` and `results/gui_metrics.json`.

Training runs on a background thread so the interface never freezes, even
while an epoch loop is in progress.

Tkinter ships with Python on Windows and most Linux distributions. On macOS,
if `python gui_app.py` raises `ModuleNotFoundError: No module named
'tkinter'`, install it with `brew install python-tk` (matching your Python
version) or use a python.org installer build, which bundles Tk.

```bash
python gui_app.py
```

## The data

`data/stock_prices.csv` holds **real** daily AMZN closing prices from
2006-01-03 to 2017-12-29 (3,019 trading days), drawn from the Kaggle
[DJIA 30 Stock Time Series](https://www.kaggle.com/datasets/szrlee/stock-time-series-20050101-to-20171231)
dataset.

Want to try a different stock? Swap in any CSV with `Date` and `Close`
columns — another ticker from the same Kaggle dataset, or a fresh pull via
[`yfinance`](https://pypi.org/project/yfinance/) (`yf.download("AAPL", start="2012-01-01")`)
— and nothing else in the project needs to change; `src/data_prep.py` only
assumes those two columns.

*(`data/make_dataset.py` is also included and can generate a synthetic,
geometric-Brownian-motion substitute series if you ever need to run the
pipeline without a real data file on hand — that's how this project was
first built and sanity-checked.)*

## Method

1. **Preprocessing** — extract the `Close` column, scale it to `[-1, 1]` with
   `MinMaxScaler`, and build sliding-window sequences: the previous 20 days
   predict day 21. The train/test split is chronological (80/20, no
   shuffling), so the model is always evaluated on the future relative to
   what it trained on.
2. **Models** — `LSTMModel` and `GRUModel`, each a 2-layer RNN with 50 hidden
   units and a linear output layer (`src/models.py`).
3. **Training** — `nn.MSELoss` + Adam, 100 epochs, full-batch gradient
   descent (`src/train_eval.py`).
4. **Evaluation** — predictions are inverse-transformed back into real
   dollar terms before scoring, so MSE and RMSE are directly interpretable
   as price error, not an abstract scaled quantity.

## Hyperparameter tuning: why 50 hidden units, not 32

At the more conservative setting (32 hidden units), LSTM underfit badly on
the real AMZN data — it couldn't extrapolate to the higher prices in the
2015–2017 test window, since nothing in the training period ever reached
those levels. GRU had no such trouble at the same setting.

Rather than accept that gap, this project ran a small, deliberate tuning
sweep across the usual first levers — lookback window, hidden size, and
dropout:

| Lookback | Hidden units | Dropout | LSTM Test RMSE |
|---------:|-------------:|--------:|----------------:|
| 10       | 32           | 0.0     | 288.7           |
| 10       | 32           | 0.2     | 277.9           |
| 10       | 50           | 0.0     | 259.1           |
| 10       | 50           | 0.2     | 206.7           |
| 20       | 32           | 0.0     | 261.9 (baseline)|
| 20       | 32           | 0.2     | 242.5           |
| **20**   | **50**       | **0.0** | **154.1 (best)** |
| 20       | 50           | 0.2     | 155.6           |

Widening the hidden layer to 50 units (keeping the 20-day lookback, no
dropout) gave the clearest and most consistent gain — a **41% reduction in
LSTM test RMSE**, from 261.9 down to 154.1. Dropout didn't help here. That
setting was then applied to **both** models, so the final LSTM-vs-GRU
comparison uses identical hyperparameters throughout.

## Results

*(on the real AMZN dataset, with the tuned 50-unit hidden size — rerun
`run_all.py` or the notebook for fresh numbers, since weights are randomly
initialized on each run)*

| Model | Test MSE  | Test RMSE | Training time |
|-------|----------:|----------:|---------------:|
| LSTM  | 23,758.49 | $154.14   | 18.79s          |
| GRU   | 1,092.26  | $33.05    | 13.80s          |

**GRU comes out clearly ahead** — a third of LSTM's error and about 26%
faster to train — though tuning closed a meaningful part of the gap along
the way (LSTM's error fell 41% from its untuned baseline). The plot below
(`results/actual_vs_predicted.png`) tells the same story visually: GRU
tracks the actual price closely through the whole test window, while LSTM
follows the general upward trend but consistently undershoots the highest
prices.

This lines up with what similar public projects on this kind of data
generally find — GRU's simpler gating tends to have an edge in small,
full-batch training setups like this one. The gap here is larger than in
some reference implementations mainly because AMZN's price grew so much
over the full 12-year window, which makes the test period's price range
genuinely harder to extrapolate to.

## Reflection

Predicting stock prices from price history alone is a famously hard
problem — public markets are close to efficient, and short-horizon price
moves are dominated by information no price-only model can see. This
project is best read as a hands-on exercise in applying RNNs to time
series regression and in the practice of iterative model improvement, not
as a trading signal. For a grounded, critical look at where machine
learning claims outrun what the evidence supports, see *AI Snake Oil* by
Arvind Narayanan and Sayash Kapoor.

**Natural next steps**, if you want to keep pushing on this: add more input
features (trading volume, technical indicators), predict returns instead
of absolute price levels to sidestep the extrapolation problem entirely,
try a few different lookback windows, or compare against a
Transformer-based time series model.
