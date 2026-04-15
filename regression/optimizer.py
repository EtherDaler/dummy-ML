import numpy as np


def _zeros_like_weights(weights: np.ndarray, state):
    if isinstance(state, np.ndarray) and state.shape == weights.shape:
        return state
    return np.zeros_like(weights, dtype=np.float64)


class SGD:
    def __init__(self, learning_rate: float = 0.01):
        self.lr = learning_rate

    def update(self, weights: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        return weights - self.lr * gradient


class Momentum:
    def __init__(self, learning_rate: float = 0.01, beta: float = 0.9):
        self.lr = learning_rate
        self.beta = beta
        self.v = None

    def update(self, weights: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        self.v = _zeros_like_weights(weights, self.v)
        self.v = self.beta * self.v - (1 - self.beta) * gradient
        return weights + self.lr * self.v


class RMSProp:
    def __init__(
        self, learning_rate: float = 0.01, beta: float = 0.9, eps: float = 1e-8
    ):
        self.lr = learning_rate
        self.beta = beta
        self.eps = eps
        self.v = None

    def update(self, weights: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        self.v = _zeros_like_weights(weights, self.v)
        self.v = self.beta * self.v + (1 - self.beta) * gradient**2
        return weights - (self.lr * gradient / (np.sqrt(self.v) + self.eps))


class Adam:
    def __init__(
        self,
        learning_rate: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.v = None
        self.m = None
        self.t = 0

    def update(self, weights: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        self.m = _zeros_like_weights(weights, self.m)
        self.v = _zeros_like_weights(weights, self.v)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2
        m_hat = self.m / (1 - self.beta1**self.t)
        v_hat = self.v / (1 - self.beta2**self.t)
        return weights - (self.lr * m_hat / (v_hat**0.5 + self.eps))
