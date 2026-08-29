"""Training loop and evaluation helpers shared by LSTM and GRU."""
import time
import numpy as np
import torch
import torch.nn as nn


def train_model(model, X_train, y_train, num_epochs=100, lr=0.01, print_every=10, on_epoch=None, should_stop=None):
    """
    Full-batch training loop.

    on_epoch: optional callback(epoch, num_epochs, loss_value) called after every
        epoch. Used by the GUI (src/gui_app.py) to stream live progress to the
        interface without changing how the CLI/notebook call this function.
    should_stop: optional zero-arg callable; if it returns True, training stops
        early after the current epoch (used by the GUI's Stop button).
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    start = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        y_pred = model(X_train)
        loss = criterion(y_pred, y_train)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if epoch % print_every == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{num_epochs} | training MSE loss: {loss.item():.6f}")
        if on_epoch is not None:
            on_epoch(epoch, num_epochs, loss.item())
        if should_stop is not None and should_stop():
            print(f"Training stopped early at epoch {epoch}/{num_epochs}")
            break
    train_time = time.time() - start
    print(f"Training finished in {train_time:.2f}s")
    return history, train_time


def evaluate_model(model, X_test, y_test, scaler):
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test)

    # invert the [-1, 1] scaling back to real price units
    y_pred = scaler.inverse_transform(y_pred_scaled.numpy())
    y_true = scaler.inverse_transform(y_test.numpy())

    mse = float(np.mean((y_pred - y_true) ** 2))
    rmse = float(np.sqrt(mse))
    return {"y_pred": y_pred.flatten(), "y_true": y_true.flatten(), "mse": mse, "rmse": rmse}
