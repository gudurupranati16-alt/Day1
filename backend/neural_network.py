import numpy as np
import pandas as pd
import joblib                          # replaces pickle — faster for numpy arrays
import torch
import torch.nn as nn
import torch.optim as optim


class NumpyScaler:
    """
    Scales features to [0, 1] using min/max.
    Replaces sklearn's MinMaxScaler — no extra dependency needed.
    """
    def __init__(self):
        self.X_min = None
        self.X_max = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Learn min/max from data and scale it."""
        self.X_min = X.min(axis=0)
        self.X_max = X.max(axis=0)
        return self._scale(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale new data using already learned min/max."""
        return self._scale(X)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        denom = self.X_max - self.X_min
        denom[denom == 0] = 1            # avoid divide by zero
        return (X - self.X_min) / denom


def train_test_split_numpy(X, y, test_size=0.2, seed=42):
    """
    Splits data into train/test sets.
    Replaces sklearn's train_test_split — pure numpy.
    """
    np.random.seed(seed)
    indices   = np.random.permutation(len(X))
    test_n    = int(len(X) * test_size)
    test_idx  = indices[:test_n]
    train_idx = indices[test_n:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error — replaces sklearn's mean_squared_error."""
    return float(np.mean((y_true - y_pred) ** 2))

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error — same unit as target score."""
    return float(np.sqrt(mse(y_true, y_pred)))


class MLP(nn.Module):
    """
    3-layer MLP for regression.
    Replaces sklearn's MLPRegressor.
    Architecture: 4 → 64 → 32 → 16 → 1
    """
    def __init__(self, input_size: int = 4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)            # single output — predicted score
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 500,
    lr: float = 0.001,
    patience: int = 20,
) -> MLP:
    """
    Train one MLP instance using PyTorch.
    Includes early stopping to prevent overfitting.
    Replaces MLPRegressor.fit().
    """
    # Convert numpy → torch tensors
    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)

    # Validation split for early stopping (10% of training data)
    val_n    = max(1, int(len(X_t) * 0.1))
    X_val, y_val = X_t[-val_n:], y_t[-val_n:]
    X_tr,  y_tr  = X_t[:-val_n], y_t[:-val_n]

    model     = MLP(input_size=X_train.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=lr)   # replaces solver="adam"
    loss_fn   = nn.MSELoss()                             # replaces mean_squared_error in training

    best_val_loss = float("inf")
    best_weights  = None
    no_improve    = 0

    model.train()
    for epoch in range(epochs):
        # --- Forward pass ---
        optimizer.zero_grad()
        preds = model(X_tr)
        loss  = loss_fn(preds, y_tr)

        # --- Backward pass ---
        loss.backward()
        optimizer.step()

        # --- Early stopping check ---
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        model.train()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights  = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break                   # stop early — no improvement for 'patience' epochs

    # Restore best weights found during training
    if best_weights:
        model.load_state_dict(best_weights)

    return model


def predict(model: MLP, X: np.ndarray) -> np.ndarray:
    """
    Run inference on numpy array.
    Replaces sklearn's model.predict().
    """
    model.eval()
    with torch.no_grad():
        X_t   = torch.tensor(X, dtype=torch.float32)
        preds = model(X_t).numpy()
    return preds


def genetic_optimization(data: pd.DataFrame, generations: int = 5, population_size: int = 5):
   

    # --- Feature / target separation -----------------------
    X = data.drop("Final_Score", axis=1).values.astype(np.float32)
    y = data["Final_Score"].values.astype(np.float32)

    # --- Scale — replaces MinMaxScaler ---------------------
    scaler   = NumpyScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Split — replaces train_test_split -----------------
    X_train, X_test, y_train, y_test = train_test_split_numpy(
        X_scaled, y, test_size=0.2, seed=42
    )

    best_model = None
    best_rmse  = float("inf")

    print("🔄 Starting Genetic Optimization…")

    for gen in range(generations):
        print(f"\n  Generation {gen + 1}/{generations}")

        for ind in range(population_size):
            model = train_model(X_train, y_train)           # PyTorch model
            preds = predict(model, X_test)                  # replaces model.predict()
            score = rmse(y_test, preds)                     # replaces mean_squared_error
            print(f"    Individual {ind + 1} — RMSE: {score:.4f}")

            if score < best_rmse:
                best_rmse  = score
                best_model = model
                print(f"    ✅ New best — RMSE: {score:.4f}")

    print(f"\n✅ Best RMSE across all generations: {best_rmse:.4f}")
    print(f"   (predictions are off by ~{best_rmse:.2f} score points on average)")

    # --- Save — replaces pickle with joblib ----------------
    joblib.dump((best_model, scaler), "model.pkl")
    print("💾 model.pkl saved (model + scaler).")

    return best_model, scaler