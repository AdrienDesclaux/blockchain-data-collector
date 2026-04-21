import numpy as np

from gamma_exposure.ml.tuning import tune_lightgbm


def _toy_data(n: int = 400, d: int = 5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int).astype(str)
    return X, y


def test_tune_lightgbm_returns_params_and_score():
    X, y = _toy_data()
    search_space = {
        "learning_rate": {"type": "log_uniform", "low": 0.01, "high": 0.1},
        "num_leaves": {"type": "int", "low": 15, "high": 31},
        "max_depth": {"type": "int", "low": 3, "high": 6},
    }
    result = tune_lightgbm(
        X=X, y=y, feature_names=[f"f{i}" for i in range(X.shape[1])],
        task="classification",
        search_space=search_space, n_trials=3, timeout_seconds=30,
        inner_folds=3, embargo_bars=10, horizon_bars=5, min_train_bars=50,
        study_path=None,
    )
    assert "best_params" in result
    assert "best_score" in result
    assert isinstance(result["best_params"], dict)
    for k in ("learning_rate", "num_leaves", "max_depth"):
        assert k in result["best_params"]
