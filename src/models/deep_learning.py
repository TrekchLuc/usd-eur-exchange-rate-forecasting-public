"""Recurrent neural networks (PyTorch) for the five-day return.

- Vanilla RNN: a hidden state updated at every time step; simple, but it
  struggles to keep information over long sequences (vanishing gradients).
- LSTM: adds a memory cell and input/forget/output gates that control what is
  kept, which eases learning of longer dependencies.
- GRU: a lighter gated design (update and reset gates) with fewer parameters
  than the LSTM.

Each sample is the sequence of the 19 standardized features over the last
``sequence_length`` trading days; the network reads it in order and a linear
layer maps the last hidden state to the predicted five-day return. Input
windows only contain days up to the prediction date. The scaler is fitted on
the training period only.
"""

import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

import config
from src.features import TARGET

RECURRENT_LAYERS = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}


class RecurrentRegressor(nn.Module):
    """Recurrent layer followed by a linear output on the last hidden state."""

    def __init__(self, cell: str, n_features: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.recurrent = RECURRENT_LAYERS[cell](
            n_features, hidden_size, num_layers=num_layers, batch_first=True
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.recurrent(x)
        return self.head(output[:, -1, :]).squeeze(-1)


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_sequences(
    features: np.ndarray, positions: np.ndarray, length: int
) -> np.ndarray:
    """Windows ``features[p - length + 1 : p + 1]`` for each row position p.

    Positions without a full window of history are not allowed.
    """
    if (positions < length - 1).any():
        raise ValueError("Not enough history for some sequences.")
    return np.stack([features[p - length + 1 : p + 1] for p in positions])


def prepare_data(
    dataset: pd.DataFrame,
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    features: list[str],
    length: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Scaled feature sequences and targets for train, validation and test.

    Sequences are cut from the full dataset so that early validation and test
    samples can use the (past) days that precede them.
    """
    train = splits[0]
    scaler = StandardScaler().fit(train[features])
    scaled = scaler.transform(dataset[features]).astype(np.float32)
    position = pd.Series(np.arange(len(dataset)), index=dataset.index)

    # Drop the first training days that lack a full input window
    first_usable = dataset.index[length - 1]
    tensors = []
    for part in splits:
        part = part[part.index >= first_usable]
        x = make_sequences(scaled, position[part.index].to_numpy(), length)
        y = part[TARGET].to_numpy(dtype=np.float32)
        tensors.append((torch.from_numpy(x), torch.from_numpy(y)))
    return tensors


def train_network(
    model: nn.Module,
    train: tuple[torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor],
    params: dict,
) -> dict[str, list[float]]:
    """Train with Adam on the MSE and early stopping on the validation loss.

    The weights of the best validation epoch are restored at the end.
    Returns the loss history per epoch.
    """
    x_train, y_train = train
    x_val, y_val = validation
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)

    history = {"train_loss": [], "val_loss": []}
    best_loss, best_state, epochs_without_gain = float("inf"), None, 0
    for _ in range(params["max_epochs"]):
        model.train()
        # Shuffling the order of training windows within the training period
        # does not leak information: the split itself stays chronological.
        order = torch.randperm(len(x_train), generator=generator)
        epoch_loss = 0.0
        for start in range(0, len(order), params["batch_size"]):
            batch = order[start : start + params["batch_size"]]
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        history["train_loss"].append(epoch_loss / len(x_train))
        history["val_loss"].append(val_loss)

        if val_loss < best_loss:
            best_loss, epochs_without_gain = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= params["patience"]:
                break

    model.load_state_dict(best_state)
    return history


def predict(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(x).numpy().astype(float)


def run_deep_learning(
    dataset: pd.DataFrame,
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    features: list[str],
    params: dict = config.DL_PARAMS,
) -> list[tuple[dict, np.ndarray]]:
    """Train RNN, LSTM and GRU and return (record, test predictions) pairs."""
    from src.train import make_record  # local import avoids a circular import

    train_t, val_t, test_t = prepare_data(
        dataset, splits, features, params["sequence_length"]
    )
    results = []
    for cell in RECURRENT_LAYERS:
        set_seed()
        model = RecurrentRegressor(
            cell, len(features), params["hidden_size"], params["num_layers"]
        )
        start = time.perf_counter()
        history = train_network(model, train_t, val_t, params)
        elapsed = time.perf_counter() - start

        test_pred = predict(model, test_t[0])
        record = make_record(
            cell,
            "Deep Learning",
            params,
            features,
            splits,
            predict(model, val_t[0]),
            test_pred,
            elapsed,
        )
        best_epoch = int(np.argmin(history["val_loss"])) + 1
        record["best_epoch"] = best_epoch
        record["loss_history"] = history
        results.append((record, test_pred))
        print(
            f"{cell:<5} best epoch {best_epoch:>3} / {len(history['val_loss'])}  "
            f"val MAE {record['val_mae_return']:.4f}  time {elapsed:.1f}s"
        )
    return results
