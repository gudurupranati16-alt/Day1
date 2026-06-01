import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional


# ── Feature columns — 19 Kaggle features ─────────────────────
FEATURE_COLUMNS = [
    "Hours_Studied", "Attendance", "Parental_Involvement",
    "Access_to_Resources", "Extracurricular_Activities", "Sleep_Hours",
    "Previous_Scores", "Motivation_Level", "Internet_Access",
    "Tutoring_Sessions", "Family_Income", "Teacher_Quality",
    "School_Type", "Peer_Influence", "Physical_Activity",
    "Learning_Disabilities", "Parental_Education_Level",
    "Distance_from_Home", "Gender",
]


# ============================================================
# 🔧  NumpyScaler — replaces MinMaxScaler
# ============================================================
class NumpyScaler:
    """
    Scales features to [0, 1] using min/max.
    Scales as float64 first to avoid precision loss on large values,
    then converts to float32 after scaling.
    """
    def __init__(self):
        self.X_min = None
        self.X_max = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Learn min/max from data and scale it."""
        X = self._to_numpy_f64(X)        # float64 for precision during scaling
        self.X_min = X.min(axis=0)
        self.X_max = X.max(axis=0)
        return self._scale(X).astype(np.float32)   # convert after scaling — safe

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale new data using already learned min/max."""
        X = self._to_numpy_f64(X)
        return self._scale(X).astype(np.float32)

    def _to_numpy_f64(self, X):
        """Convert any input to float64 numpy array."""
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        denom = self.X_max - self.X_min
        denom[denom == 0] = 1            # avoid divide by zero
        return (X - self.X_min) / denom


# ============================================================
# 🔧  NumPy — replaces train_test_split
# ============================================================
def train_test_split_numpy(X, y, test_size=0.2, seed=42):
    """Splits data into train/test sets — pure numpy."""
    np.random.seed(seed)
    indices   = np.random.permutation(len(X))
    test_n    = int(len(X) * test_size)
    test_idx  = indices[:test_n]
    train_idx = indices[test_n:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# ============================================================
# 🔧  NumPy — replaces mean_squared_error
# ============================================================
def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error."""
    return float(np.mean((y_true - y_pred) ** 2))

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error — same unit as target score."""
    return float(np.sqrt(mse(y_true, y_pred)))


# ============================================================
# 🧠  PyTorch Neural Network — replaces MLPRegressor
# ============================================================
class MLP(nn.Module):
    """
    4-layer MLP for regression.
    Updated architecture for 19 input features:
    19 → 128 → 64 → 32 → 16 → 1
    Original was 4 → 64 → 32 → 16 → 1 for only 4 features.
    Larger first layer needed to handle more input features.
    """
    def __init__(self, input_size: int = 19):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),   # wider — handles 19 features
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)              # single output — predicted score
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Convenience method — replaces sklearn's model.predict()."""
        self.eval()
        with torch.no_grad():
            X_t = torch.tensor(np.asarray(X, dtype=np.float32))
            preds = self(X_t).numpy()
        return preds


# ============================================================
# 🧠  Training loop — replaces model.fit()
# ============================================================
def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 500,
    lr: float = 0.001,
    patience: int = 20,
    seed: Optional[int] = None,
) -> MLP:
    """
    Train one MLP instance using PyTorch.
    Includes early stopping to prevent overfitting.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    # Convert numpy → torch tensors
    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)

    # Validation split for early stopping (10% of training data)
    val_n        = max(1, int(len(X_t) * 0.1))
    X_val, y_val = X_t[-val_n:], y_t[-val_n:]
    X_tr,  y_tr  = X_t[:-val_n], y_t[:-val_n]

    model     = MLP(input_size=X_train.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn   = nn.MSELoss()

    best_val_loss = float("inf")
    best_weights  = None
    no_improve    = 0

    model.train()
    for epoch in range(epochs):
        # Forward pass
        optimizer.zero_grad()
        preds = model(X_tr)
        loss  = loss_fn(preds, y_tr)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Early stopping check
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
                break

    # Restore best weights
    if best_weights:
        model.load_state_dict(best_weights)

    return model


# ============================================================
# 🔧  Prediction helper — replaces model.predict()
# ============================================================
def predict(model: MLP, X: np.ndarray) -> np.ndarray:
    """Run inference on numpy array."""
    model.eval()
    with torch.no_grad():
        X_t   = torch.tensor(X, dtype=torch.float32)
        preds = model(X_t).numpy()
    return preds


# ============================================================
# 🧬  Genetic Algorithm Optimization
# ============================================================
def genetic_optimization(data: pd.DataFrame, generations: int = 5, population_size: int = 5):
    """
    Genetic algorithm over multiple PyTorch MLP models.
    Each individual is a freshly trained MLP (random weight init = mutation).
    Selection keeps the lowest RMSE model across all generations.
    """

    # --- Feature / target separation -----------------------
    X = data.drop("Final_Score", axis=1)
    y = data["Final_Score"].values.astype(np.float32)

    print(f"📊 Features : {X.shape[1]} columns, {X.shape[0]} rows")
    print(f"🎯 Target   : Final_Score — range {y.min():.0f} to {y.max():.0f}")

    # --- Scale — float64 first then convert to float32 -----
    scaler   = NumpyScaler()
    X_scaled = scaler.fit_transform(X)         # returns float32 safely

    # --- Split — replaces train_test_split -----------------
    X_train, X_test, y_train, y_test = train_test_split_numpy(
        X_scaled, y, test_size=0.2, seed=42
    )

    best_model = None
    best_rmse  = float("inf")

    print(f"\n🔄 Starting Genetic Optimization…")
    print(f"   Total models to train: {generations * population_size}")

    for gen in range(generations):
        print(f"\n  Generation {gen + 1}/{generations}")

        for ind in range(population_size):
            model = train_model(X_train, y_train)
            preds = predict(model, X_test)
            score = rmse(y_test, preds)
            print(f"    Individual {ind + 1} — RMSE: {score:.4f}")

            if score < best_rmse:
                best_rmse  = score
                best_model = model
                print(f"    ✅ New best — RMSE: {score:.4f}")

    print(f"\n✅ Best RMSE: {best_rmse:.4f}  (off by ~{best_rmse:.2f} points on average)")

    # --- Save model + scaler + feature columns -------------
    # Feature columns saved so app.py always uses correct order
    joblib.dump((best_model, scaler, FEATURE_COLUMNS), "model.pkl")
    print("💾 model.pkl saved (model + scaler + feature columns).")

    return best_model, scaler