import numpy as np


class MSELoss:
    def __init__(self):
        pass

    def forward(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        return np.mean((y - y_pred) ** 2)

    def grad(self, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        n = y.shape[0]
        return (2 / n) * (y_pred - y)


class MAELoss:
    def __init__(self):
        pass

    def forward(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        return np.mean(np.abs(y - y_pred))

    def grad(self, y: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        n = y.shape[0]
        return np.sign(y_pred - y + eps) / n


class LogLoss:
    def __init__(self):
        pass

    def forward(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        eps = 1e-12
        p = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def grad(self, y, y_pred):
        """d(mean BCE)/d p — для логистической регрессии в `fit` используйте градиент по z."""
        eps = 1e-12
        p = np.clip(y_pred, eps, 1 - eps)
        n = y.shape[0]
        return (1.0 / n) * (p - y) / (p * (1 - p))


class L1:
    def __init__(self, alpha: float):
        self.alpha = alpha

    def forward(self, weights: np.ndarray) -> float:
        return self.alpha * np.sum(np.abs(weights))

    def grad(self, weights: np.ndarray) -> np.ndarray:
        return self.alpha * np.sign(weights)


class L2:
    def __init__(self, alpha: float):
        self.alpha = alpha

    def forward(self, weights: np.ndarray) -> float:
        return self.alpha * np.sum(weights ** 2)

    def grad(self, weights: np.ndarray) -> np.ndarray:
        return 2 * self.alpha * weights


class ElasticNet:
    def __init__(self, alpha: float, l1_ratio: float):
        self.alpha = alpha
        self.l1_ratio = l1_ratio

    def forward(self, weights: np.ndarray) -> float:
        return self.alpha * (self.l1_ratio * np.sum(np.abs(weights)) + (1 - self.l1_ratio) * np.sum(weights ** 2))

    def grad(self, weights: np.ndarray) -> np.ndarray:
        return self.alpha * (self.l1_ratio * np.sign(weights) + (1 - self.l1_ratio) * 2 * weights)


def r2_score(y: np.ndarray, y_pred: np.ndarray) -> float:
    return 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)


def explained_variance_score(y: np.ndarray, y_pred: np.ndarray) -> float:
    return 1 - np.var(y - y_pred) / np.var(y)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MSE, RMSE, MAE, R² и explained variance для векторов одинаковой длины."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    vy = float(np.var(y_true))
    if vy > 1e-12:
        ev = float(1 - np.var(y_true - y_pred) / vy)
    else:
        ev = float("nan")
    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "explained_variance": ev,
    }
