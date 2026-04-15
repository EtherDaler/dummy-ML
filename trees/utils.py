import numpy as np


def gini_criterion(y: np.ndarray) -> float:
    """
    Calculate the Gini impurity of the target variable.
    G = 1 - sum(p^2)
    """
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return 1 - np.sum(p ** 2)


def entropy_criterion(y: np.ndarray) -> float:
    """
    Calculate the entropy of the target variable.
    H = - sum(p * log(p))
    """
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))


def mse_criterion(y: np.ndarray) -> float:
    """
    Calculate the mean squared error of the target variable.
    MSE = 1/n * sum((y - y_hat)^2)
    """
    return np.mean((y - y.mean()) ** 2)


def mae_criterion(y: np.ndarray) -> float:
    """
    Calculate the mean absolute error of the target variable.
    MAE = 1/n * sum(|y - y_hat|)
    """
    return np.mean(np.abs(y - np.median(y)))


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_size: float = 0.6,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Split (X, y) into train / validation / test by row indices.
    Fractions must sum to 1.0.
    """
    if abs(train_size + val_size + test_size - 1.0) > 1e-6:
        raise ValueError("train_size + val_size + test_size must equal 1.0")
    X = np.asarray(X)
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n)
    n_train = int(round(n * train_size))
    n_val = int(round(n * val_size))
    n_test = n - n_train - n_val
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray = None,
) -> tuple:
    """
    Returns (matrix, labels) where matrix[i, j] is count of true=labels[i], pred=labels[j].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.sort(labels)
    n = len(labels)
    mat = np.zeros((n, n), dtype=np.int64)
    idx = {v: i for i, v in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            mat[idx[t], idx[p]] += 1
    return mat, labels


def _precision_recall_f1_per_class(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray):
    precisions = []
    recalls = []
    f1s = []
    supports = []
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        support = int(np.sum(y_true == c))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        supports.append(support)
    return np.array(precisions), np.array(recalls), np.array(f1s), np.array(supports)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray = None,
) -> dict:
    """
    Multiclass: accuracy, macro/weighted precision, recall, F1, confusion matrix.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.sort(np.unique(np.concatenate([y_true, y_pred])))
    p, r, f1, support = _precision_recall_f1_per_class(y_true, y_pred, labels)
    total = support.sum()
    weights = support / total if total > 0 else support
    mat, lab = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision_macro": float(np.mean(p)),
        "recall_macro": float(np.mean(r)),
        "f1_macro": float(np.mean(f1)),
        "precision_weighted": float(np.sum(p * weights)),
        "recall_weighted": float(np.sum(r * weights)),
        "f1_weighted": float(np.sum(f1 * weights)),
        "confusion_matrix": mat,
        "labels": lab,
        "per_class_precision": p,
        "per_class_recall": r,
        "per_class_f1": f1,
        "support": support,
    }


def print_metrics_report(name: str, metrics: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
    print(f"F1 (macro):         {metrics['f1_macro']:.4f}")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (weighted):    {metrics['recall_weighted']:.4f}")
    print(f"F1 (weighted):        {metrics['f1_weighted']:.4f}")
    print("Confusion matrix (rows=true, cols=pred):")
    labels = metrics["labels"]
    mat = metrics["confusion_matrix"]
    header = " " * 6 + "".join(f"{int(l):>6}" for l in labels)
    print(header)
    for i, row_label in enumerate(labels):
        row_str = "".join(f"{mat[i, j]:>6}" for j in range(mat.shape[1]))
        print(f"{int(row_label):>4} |{row_str}")


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot <= 0:
        return 1.0 if ss_res <= 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def explained_variance_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Доля дисперсии y, объяснённая предсказаниями (1 - Var(y - y_hat) / Var(y))."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_true - y_pred
    var_y = np.var(y_true)
    if var_y <= 0:
        return 1.0 if np.allclose(diff, 0) else 0.0
    return float(1.0 - np.var(diff) / var_y)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    MAE, MSE, RMSE, R², explained variance.
    Дополнительно: доля совпадений после округления до целого (удобно для ordinal quality 0–10).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    y_rt = np.rint(y_true).astype(np.int64)
    y_rp = np.rint(y_pred).astype(np.int64)
    acc_rounded = float(np.mean(y_rt == y_rp))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2_score(y_true, y_pred),
        "explained_variance": explained_variance_score(y_true, y_pred),
        "accuracy_rounded": acc_rounded,
    }


def print_regression_metrics_report(name: str, metrics: dict) -> None:
    print(f"\n=== {name} (regression) ===")
    print(f"MAE (mean absolute error):     {metrics['mae']:.4f}")
    print(f"MSE (mean squared error):      {metrics['mse']:.4f}")
    print(f"RMSE (root mean squared error): {metrics['rmse']:.4f}")
    print(f"R² (coefficient of determination): {metrics['r2']:.4f}")
    print(f"Explained variance:            {metrics['explained_variance']:.4f}")
    print(f"Accuracy (rounded to int):     {metrics['accuracy_rounded']:.4f}")