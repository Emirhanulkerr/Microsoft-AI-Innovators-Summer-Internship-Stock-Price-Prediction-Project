"""
End-to-end run: prepare data, train LSTM and GRU, evaluate, compare, and save
plots + a results table. Mirrors exactly what the notebook does, useful for
a quick command-line sanity check (`python run_all.py`).
"""
import json
import os
import torch
import matplotlib.pyplot as plt

from src.data_prep import prepare_data
from src.models import LSTMModel, GRUModel
from src.train_eval import train_model, evaluate_model

torch.manual_seed(0)

LOOKBACK = 20
HIDDEN_DIM = 50  # tuned per Day 24 of the plan: 50 gave a much better LSTM fit than 32 on this data
NUM_LAYERS = 2
EPOCHS = 100
LR = 0.01

os.makedirs("results", exist_ok=True)

data = prepare_data("data/stock_prices.csv", lookback=LOOKBACK)
print(f"Train sequences: {data['X_train'].shape}, Test sequences: {data['X_test'].shape}")

results = {}
for name, ModelClass in [("LSTM", LSTMModel), ("GRU", GRUModel)]:
    print(f"\n=== Training {name} ===")
    model = ModelClass(input_dim=1, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, output_dim=1)
    history, train_time = train_model(model, data["X_train"], data["y_train"], num_epochs=EPOCHS, lr=LR)
    metrics = evaluate_model(model, data["X_test"], data["y_test"], data["scaler"])
    results[name] = {
        "mse": metrics["mse"],
        "rmse": metrics["rmse"],
        "train_time_sec": train_time,
        "y_pred": metrics["y_pred"],
        "y_true": metrics["y_true"],
        "history": history,
    }
    print(f"{name} -> Test MSE: {metrics['mse']:.4f} | Test RMSE: {metrics['rmse']:.4f} | Train time: {train_time:.2f}s")

# ---- Comparison table ----
print("\n=== LSTM vs GRU comparison ===")
print(f"{'Model':6s} {'Test MSE':>12s} {'Test RMSE':>12s} {'Train time (s)':>16s}")
for name in ["LSTM", "GRU"]:
    r = results[name]
    print(f"{name:6s} {r['mse']:12.4f} {r['rmse']:12.4f} {r['train_time_sec']:16.2f}")

winner = min(results, key=lambda k: results[k]["rmse"])
print(f"\nLower test RMSE: {winner}")

with open("results/metrics.json", "w") as f:
    json.dump(
        {k: {kk: vv for kk, vv in v.items() if kk not in ("y_pred", "y_true", "history")} for k, v in results.items()},
        f, indent=2,
    )

# ---- Plots ----
plt.figure(figsize=(10, 5))
for name in ["LSTM", "GRU"]:
    plt.plot(results[name]["y_true"], label="Actual" if name == "LSTM" else None, color="black", linewidth=1)
    plt.plot(results[name]["y_pred"], label=f"{name} predicted", alpha=0.8)
plt.title("Actual vs Predicted Close Price (test period)")
plt.xlabel("Test day index")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.savefig("results/actual_vs_predicted.png", dpi=150)
print("Saved results/actual_vs_predicted.png")

plt.figure(figsize=(10, 4))
for name in ["LSTM", "GRU"]:
    plt.plot(results[name]["history"], label=f"{name} training loss")
plt.title("Training loss (MSE, scaled space)")
plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.yscale("log")
plt.legend()
plt.tight_layout()
plt.savefig("results/training_loss.png", dpi=150)
print("Saved results/training_loss.png")
