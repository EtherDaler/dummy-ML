import numpy as np

from trees.decision_tree import DecisionTree


class RandomForest:
    def __init__(
        self,
        n_trees: int = 100,
        min_samples_split: int = 2,
        max_depth: int = float('inf'),
        n_features: int = None,
        regression: bool = False,
        criterion: callable = None,
        random_state: int = 42,
    ):
        self.n_trees = n_trees
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.regression = regression
        self.criterion = criterion
        self.random_state = random_state
        self.trees: list[DecisionTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForest':
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError('X must be 2-dimensional.')
        if len(y) != len(X):
            raise ValueError('X and y must have the same number of samples.')

        self.trees = []
        base_seed = self.random_state
        for i in range(self.n_trees):
            tree = DecisionTree(
                X,
                y,
                min_samples_split=self.min_samples_split,
                max_depth=self.max_depth,
                n_features=self.n_features,
                use_random_feature_subspace=True,
                regression=self.regression,
                criterion=self.criterion,
                random_state=base_seed + i,
            )
            tree.fit()
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.trees:
            raise ValueError('The forest is not fitted; call fit() first.')

        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        preds = np.stack([tree.predict(X) for tree in self.trees], axis=0)

        if self.regression:
            return np.mean(preds, axis=0)

        n_samples = preds.shape[1]
        out = np.empty(n_samples, dtype=preds.dtype)
        for j in range(n_samples):
            col = preds[:, j]
            unique, counts = np.unique(col, return_counts=True)
            out[j] = unique[np.argmax(counts)]
        return out
