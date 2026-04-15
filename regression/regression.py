import numpy as np

from regression.utils import MSELoss, LogLoss
from regression.optimizer import SGD


class LinearRegression:
    def __init__(
        self,
        learning_rate: float = 0.01,
        max_epochs: int = 1000,
        eps: float = 1e-7,
        batch_size: int = 128,
        random_state: int = 42,
        loss=MSELoss,
        regularization: callable = None,
        alpha: float = 0.01,
        optimizer: callable = SGD,
        **kwargs,
    ):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.eps = eps
        self.batch_size = batch_size
        self.random_state = random_state
        self.weights = None
        self.bias = None
        self.rng = np.random.default_rng(random_state)
        self.loss = loss() if isinstance(loss, type) else loss
        if regularization:
            self.regularization = regularization(alpha)
        else:
            self.regularization = None
        self._Optimizer = optimizer
        self._optimizer_kwargs = kwargs
        self.optimizer = None
        self.loss_history = []
        self.epoch_loss_history = []
        self.regularization_history = []
        self.weights_history = []
        self.bias_history = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of samples")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or Inf")
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or Inf")

        self.loss_history = []
        self.epoch_loss_history = []
        self.regularization_history = []
        self.weights_history = []
        self.bias_history = []
        self.rng = np.random.default_rng(self.random_state)
        self.optimizer = self._Optimizer(self.learning_rate, **self._optimizer_kwargs)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features + 1)
        X_aug = np.insert(X, 0, 1, axis=1)

        for epoch in range(self.max_epochs):
            indices = self.rng.permutation(n_samples)
            batches = [
                indices[i : i + self.batch_size]
                for i in range(0, n_samples, self.batch_size)
            ]
            epoch_batch_losses = []

            for batch in batches:
                X_batch = X_aug[batch]
                y_batch = y[batch]
                y_pred = X_batch @ self.weights
                loss_val = self.loss.forward(y_batch, y_pred)
                dl_dy = self.loss.grad(y_batch, y_pred)
                gradient = X_batch.T @ dl_dy
                if self.regularization:
                    w = self.weights.copy()
                    w[0] = 0.0
                    loss_val = loss_val + self.regularization.forward(w)
                    gradient = gradient + self.regularization.grad(w)
                    self.regularization_history.append(self.regularization.forward(w))
                self.weights = self.optimizer.update(self.weights, gradient)
                self.loss_history.append(loss_val)
                epoch_batch_losses.append(loss_val)
                self.weights_history.append(self.weights.copy())
                self.bias = float(self.weights[0])
                self.bias_history.append(self.bias)

            self.epoch_loss_history.append(float(np.mean(epoch_batch_losses)))

            if len(self.epoch_loss_history) >= 2:
                if (
                    abs(
                        self.epoch_loss_history[-1] - self.epoch_loss_history[-2]
                    )
                    < self.eps
                ):
                    break

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise ValueError("Model is not fitted; call fit() first.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.weights) - 1:
            raise ValueError(
                f"Expected {len(self.weights) - 1} features, got {X.shape[1]}."
            )
        X_aug = np.insert(X, 0, 1, axis=1)
        return X_aug @ self.weights


class LogisticRegression:
    def __init__(
        self,
        learning_rate: float = 0.01,
        max_epochs: int = 1000,
        eps: float = 1e-7,
        batch_size: int = 128,
        random_state: int = 42,
        regularization: callable = None,
        alpha: float = 0.01,
        optimizer: callable = SGD,
        **kwargs
    ):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.eps = eps
        self.batch_size = batch_size
        self.random_state = random_state
        self.weights = None
        self.bias = None
        self.rng = np.random.default_rng(random_state)
        if regularization:
            self.regularization = regularization(alpha)
        else:
            self.regularization = None
        self._Optimizer = optimizer
        self._optimizer_kwargs = kwargs
        self.optimizer = None
        self.loss_history = []
        self.epoch_loss_history = []
        self.regularization_history = []
        self.weights_history = []
        self.bias_history = []
        self.loss = LogLoss()

    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        z = np.clip(np.asarray(z, dtype=np.float64), -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray = None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of samples")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or Inf")
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or Inf")

        n_samples = len(y)
        if sample_weight is None:
            sw = np.ones(n_samples, dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64).ravel()
            if len(sw) != n_samples:
                raise ValueError("sample_weight must have the same length as y")
            if not np.isfinite(sw).all() or (sw < 0).any():
                raise ValueError("sample_weight must be finite and non-negative")

        self.loss_history = []
        self.epoch_loss_history = []
        self.regularization_history = []
        self.weights_history = []
        self.bias_history = []
        self.rng = np.random.default_rng(self.random_state)
        self.optimizer = self._Optimizer(self.learning_rate, **self._optimizer_kwargs)

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features + 1)
        X_aug = np.insert(X, 0, 1, axis=1)

        for epoch in range(self.max_epochs):
            indices = self.rng.permutation(n_samples)
            batches = [
                indices[i : i + self.batch_size]
                for i in range(0, n_samples, self.batch_size)
            ]
            epoch_batch_losses = []
            
            for batch in batches:
                X_batch = X_aug[batch]
                y_batch = y[batch]
                w_batch = sw[batch]
                sw_sum = float(np.sum(w_batch))
                if sw_sum <= 0.0:
                    continue
                z = X_batch @ self.weights
                y_pred = self.sigmoid(z)
                eps = 1e-12
                pc = np.clip(y_pred, eps, 1.0 - eps)
                bce = -(y_batch * np.log(pc) + (1.0 - y_batch) * np.log(1.0 - pc))
                loss_val = float(np.sum(w_batch * bce) / sw_sum)
                # Взвешенный BCE: dL/dz_i = (w_i / sum w_batch) * (p_i - y_i)
                dl_dz = (y_pred - y_batch) * w_batch / sw_sum
                gradient = X_batch.T @ dl_dz
                if self.regularization:
                    w = self.weights.copy()
                    w[0] = 0.0
                    loss_val = loss_val + self.regularization.forward(w)
                    gradient = gradient + self.regularization.grad(w)
                    self.regularization_history.append(self.regularization.forward(w))
                self.weights = self.optimizer.update(self.weights, gradient)
                self.loss_history.append(loss_val)
                epoch_batch_losses.append(loss_val)
                self.weights_history.append(self.weights.copy())
                self.bias = float(self.weights[0])
                self.bias_history.append(self.bias)

            self.epoch_loss_history.append(float(np.mean(epoch_batch_losses)))

            if len(self.epoch_loss_history) >= 2:
                if (
                    abs(
                        self.epoch_loss_history[-1] - self.epoch_loss_history[-2]
                    )
                    < self.eps
                ):
                    break

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise ValueError("Model is not fitted; call fit() first.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.weights) - 1:
            raise ValueError(
                f"Expected {len(self.weights) - 1} features, got {X.shape[1]}."
            )
        X_aug = np.insert(X, 0, 1, axis=1)
        return self.sigmoid(X_aug @ self.weights)
