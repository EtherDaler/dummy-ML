import numpy as np


class PCA:
    def __init__(self, n_components: int):
        self.n_components = n_components
        self.components = None
        self.mean = None

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or Inf")

        n_samples, n_features = X.shape
        if self.n_components > n_features:
            raise ValueError(
                f"n_components ({self.n_components}) cannot exceed n_features ({n_features})"
            )

        # Центрирование: главные компоненты — в пространстве относительно среднего
        self.mean = X.mean(axis=0)
        Xc = X - self.mean

        # Ковариация признаков: Xc.T shape (n_features, n_samples)
        cov = np.cov(Xc, rowvar=False)

        # Симметричная PSD-матрица — eigh даёт вещественные значения и ортонормированные векторы
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        # Столбцы eigenvectors — собственные векторы; сортируем по убыванию λ
        idxs = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idxs]
        # Строки — главные оси (как в sklearn: components_ shape (n_components, n_features))
        self.components = eigenvectors[:, : self.n_components].T

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.components is None or self.mean is None:
            raise ValueError("Call fit() before transform().")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or Inf")
        if X.shape[1] != self.components.shape[1]:
            raise ValueError(
                f"Expected {self.components.shape[1]} features, got {X.shape[1]}."
            )
        Xc = X - self.mean
        return Xc @ self.components.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)