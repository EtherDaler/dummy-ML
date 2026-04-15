import numpy as np

from trees.utils import gini_criterion, mae_criterion, mse_criterion


class Node:
    def __init__(
        self,
        feature: int = None,
        threshold: float = None,
        left: 'Node' = None,
        right: 'Node' = None,
        value: float = None,
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value



class DecisionTree:
    """
    If use_random_feature_subspace is True, at each split only a random subset of
    features is considered (as in trees inside a random forest). Otherwise all
    features are evaluated (classic decision tree).
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        min_samples_split: int = 2,
        max_depth: int = float('inf'),
        n_features: int = None,
        use_random_feature_subspace: bool = False,
        regression: bool = False,
        criterion: callable = None,
        random_state: int = 42,
    ):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.use_random_feature_subspace = use_random_feature_subspace
        self.X = X
        self.y = y
        self.tree: Node = None
        self.regression = regression
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)
        if criterion is None:
            self.criterion = mse_criterion if regression else gini_criterion
        else:
            self.criterion = criterion

    def bootstrap_sample(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """
        Bootstrap sample the input data.
        """
        n_samples = len(y)
        indices = self._rng.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]

    def fit(self):
        if self.use_random_feature_subspace:
            bootstrap_X, bootstrap_y = self.bootstrap_sample(self.X, self.y)
            self.tree = self.build_tree(bootstrap_X, bootstrap_y)
        else:
            self.tree = self.build_tree(self.X, self.y)

    def _predict_row(self, x: np.ndarray, node: Node):
        """
        Predict the target variable for a single row.
        """
        if node.left is None and node.right is None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_row(x, node.left)
        return self._predict_row(x, node.right)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the target variable for the input data.
        """
        if self.tree is None:
            raise ValueError("The tree is not fitted; call fit() first.")
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.X.shape[1]:
            raise ValueError(
                f"Expected {self.X.shape[1]} features, got {X.shape[1]}."
            )
        return np.array([self._predict_row(row, self.tree) for row in X])

    def _leaf_value(self, y: np.ndarray):
        if self.regression:
            if self.criterion is mae_criterion:
                return float(np.median(y))
            return float(np.mean(y))
        unique, counts = np.unique(y, return_counts=True)
        return unique[np.argmax(counts)]

    def _feature_indices(self, n_cols: int) -> np.ndarray:
        """
        Indices of features to try at this split: all columns for a classic tree,
        or a random subset when use_random_feature_subspace is True (RF-style).
        """
        if not self.use_random_feature_subspace:
            return np.arange(n_cols)
        if self.n_features is None:
            k = max(1, int(np.sqrt(n_cols)))
        else:
            k = min(self.n_features, n_cols)
        return self._rng.choice(n_cols, size=k, replace=False)

    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> Node:
        n_samples = len(y)
        if n_samples == 0:
            return Node(value=0.0)
        if (depth >= self.max_depth or n_samples < self.min_samples_split) or (
            not self.regression and len(np.unique(y)) == 1
        ):
            return Node(value=self._leaf_value(y))

        best_feature, best_threshold = self.best_split(X, y, self.criterion)
        if best_feature is None:
            return Node(value=self._leaf_value(y))

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = X[:, best_feature] > best_threshold
        left = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        right = self.build_tree(X[right_mask], y[right_mask], depth + 1)
        return Node(feature=best_feature, threshold=best_threshold, left=left, right=right)

    def information_gain(self, y: np.ndarray, y1: np.ndarray, y2: np.ndarray, criterion: callable) -> float:
        """
        Calculate the information gain of the target variable.
        """
        return criterion(y) - (len(y1) / len(y)) * criterion(y1) - (len(y2) / len(y)) * criterion(y2)

    def best_split(self, X: np.ndarray, y: np.ndarray, criterion: callable) -> tuple:
        """
        Find the best split for the target variable on the current node subset (X, y).
        """
        best_gain = 0.0
        best_feature = None
        best_threshold = None
        for feature in self._feature_indices(X.shape[1]):
            for threshold in np.unique(X[:, feature]):
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold
                if left_mask.sum() < self.min_samples_split or right_mask.sum() < self.min_samples_split:
                    continue
                gain = self.information_gain(y, y[left_mask], y[right_mask], criterion)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        return best_feature, best_threshold

