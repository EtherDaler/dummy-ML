import numpy as np

from trees.decision_tree import DecisionTree
from trees.utils import mse_criterion


class Boosting:
    """
    Градиентный бустинг для регрессии с функцией потерь Хьюбера (δ=1).
    На каждой итерации дерево обучается на псевдо-остатках: отрицательный градиент
    потерь по текущему предсказанию (−∂L/∂F), что для Хьюбера совпадает
    с направлением «приведения» предсказания к y.

    При subsample < 1.0 используется стохастический бустинг: каждое дерево
    обучается на случайной подвыборке строк (без возвращения), затем предсказание
    дерева считается на полной выборке для обновления модели (как в sklearn).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        subsample: float = 1.0,
        random_state: int = 42,
        delta: float = 1.0,
    ):
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must be in (0, 1].")
        self.n_estimators = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.subsample = subsample
        self.random_state = random_state
        self.delta = delta
        self.trees: list[DecisionTree] = []
        self.base_pred: float | None = None
        self.history_: dict[str, list[float]] | None = None

    def huber_loss(self, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Элементы L(y, F) для сравнения с δ."""
        r = y - y_pred
        d = self.delta
        return np.where(
            np.abs(r) <= d,
            0.5 * r**2,
            d * np.abs(r) - 0.5 * d**2,
        )

    def huber_loss_mean(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(self.huber_loss(y, y_pred)))

    def _pseudo_residuals(self, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Отрицательный градиент Huber: −∂L/∂F = r при |r|≤δ, иначе δ·sign(r), r = y−F."""
        r = y - y_pred
        d = self.delta
        return np.where(np.abs(r) <= d, r, d * np.sign(r))

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        record_history: bool = False,
    ) -> "Boosting":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional.")
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of samples.")

        self.trees = []
        self.base_pred = float(np.mean(y))
        current_predictions = np.full(y.shape, self.base_pred, dtype=np.float64)

        train_loss = []
        val_loss = []
        n_samples = len(y)
        rng = np.random.default_rng(self.random_state)

        for i in range(self.n_estimators):
            pseudo = self._pseudo_residuals(y, current_predictions)

            if self.subsample < 1.0:
                n_sub = max(self.min_samples_split * 2, int(self.subsample * n_samples))
                n_sub = min(n_sub, n_samples)
                idx = rng.choice(n_samples, size=n_sub, replace=False)
                X_fit, pseudo_fit = X[idx], pseudo[idx]
            else:
                X_fit, pseudo_fit = X, pseudo

            tree = DecisionTree(
                X_fit,
                pseudo_fit,
                min_samples_split=self.min_samples_split,
                max_depth=self.max_depth,
                n_features=None,
                use_random_feature_subspace=False,
                regression=True,
                criterion=mse_criterion,
                random_state=self.random_state + i,
            )
            tree.fit()
            tree_preds = tree.predict(X)
            current_predictions += self.lr * tree_preds
            self.trees.append(tree)

            if record_history:
                train_loss.append(self.huber_loss_mean(y, current_predictions))
                if X_val is not None and y_val is not None:
                    val_loss.append(
                        self.huber_loss_mean(np.asarray(y_val, dtype=np.float64), self.predict(X_val))
                    )

        if record_history:
            self.history_ = {"train_huber_mean": train_loss}
            if val_loss:
                self.history_["val_huber_mean"] = val_loss
        else:
            self.history_ = None
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.base_pred is None:
            raise ValueError("Model is not fitted; call fit() first.")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        y_pred = np.full(X.shape[0], self.base_pred, dtype=np.float64)
        for tree in self.trees:
            y_pred += self.lr * tree.predict(X)
        return y_pred
