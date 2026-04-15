import csv
import numpy as np

from random_forest import RandomForest
from utils import (
    mae_criterion,
    print_regression_metrics_report,
    regression_metrics,
    train_val_test_split,
)

RANDOM_STATE = 42


def load_wine_csv(path: str):
    with open(path, newline="") as f:
        reader = csv.reader(f, delimiter=";")
        header = [c.strip('"') for c in next(reader)]
        rows = [[float(x) for x in row] for row in reader]
    data = np.array(rows, dtype=np.float64)
    return header, data


header_w, white = load_wine_csv("data/wine_ds/winequality-white.csv")
header_r, red = load_wine_csv("data/wine_ds/winequality-red.csv")
assert header_w == header_r

quality_idx = header_w.index("quality")

white_X = np.hstack(
    [np.delete(white, quality_idx, axis=1), np.zeros((len(white), 1), dtype=np.float64)]
)
red_X = np.hstack([np.delete(red, quality_idx, axis=1), np.ones((len(red), 1), dtype=np.float64)])
X = np.vstack([white_X, red_X])
y = np.concatenate([white[:, quality_idx], red[:, quality_idx]]).astype(np.float64)

X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(
    X,
    y,
    train_size=0.6,
    val_size=0.2,
    test_size=0.2,
    random_state=RANDOM_STATE,
)

n_features = X.shape[1]
max_features_split = max(1, int(np.sqrt(n_features)))

model = RandomForest(
    n_trees=60,
    min_samples_split=6,
    max_depth=18,
    n_features=max_features_split,
    regression=True,
    criterion=mae_criterion,
    random_state=RANDOM_STATE,
)
model.fit(X_train, y_train)

metrics_val = regression_metrics(y_val, model.predict(X_val))
metrics_test = regression_metrics(y_test, model.predict(X_test))

print_regression_metrics_report("Validation", metrics_val)
print_regression_metrics_report("Test", metrics_test)
