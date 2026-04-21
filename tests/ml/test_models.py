import numpy as np

from gamma_exposure.ml.models.naive import GexSignHeuristic, PersistenceClassifier


def test_persistence_classifier_predicts_last_sign():
    m = PersistenceClassifier()
    X = np.array([[0.0], [0.01], [-0.02], [0.005]])
    y = np.array(["flat", "up", "down", "up"])
    m.fit(X, y, feature_names=["ret_1"])
    preds = m.predict(X)
    assert preds.shape == (4,)
    assert set(preds.tolist()).issubset({"up", "flat", "down"})


def test_gex_sign_heuristic_classes():
    m = GexSignHeuristic()
    X = np.array([[1e8, 0.01], [-1e8, -0.01]])
    y = np.array(["flat", "down"])
    m.fit(X, y, feature_names=["total_gex", "ret_1"])
    preds = m.predict(X)
    assert preds.shape == (2,)


def test_linear_classifier_fit_predict_proba():
    from gamma_exposure.ml.models.linear import LinearClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = np.where(X[:, 0] > 0, "up", "down")
    m = LinearClassifier(C=1.0)
    m.fit(X, y, feature_names=["a", "b", "c", "d"])
    preds = m.predict(X)
    assert preds.shape == (200,)
    proba = m.predict_proba(X)
    assert proba.shape == (200, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_linear_regressor_fit_predict():
    from gamma_exposure.ml.models.linear import LinearRegressor

    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=200)
    m = LinearRegressor(alpha=1.0)
    m.fit(X, y, feature_names=["a", "b", "c"])
    preds = m.predict(X)
    assert preds.shape == (200,)
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    assert r2 > 0.8


def test_gbm_classifier_fits_toy_data():
    from gamma_exposure.ml.models.gbm import GBMClassifier

    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 5))
    y = np.where(X[:, 0] + X[:, 1] > 0, "up", "down")
    m = GBMClassifier(params={"n_estimators": 50, "max_depth": 3, "verbose": -1})
    m.fit(X, y, feature_names=["f0", "f1", "f2", "f3", "f4"])
    preds = m.predict(X)
    assert preds.shape == (300,)
    proba = m.predict_proba(X)
    assert proba.shape[0] == 300
    fi = m.feature_importances()
    assert len(fi) == 5


def test_gbm_regressor_fits_toy_data():
    from gamma_exposure.ml.models.gbm import GBMRegressor

    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] ** 2 + rng.normal(scale=0.1, size=300)
    m = GBMRegressor(params={"n_estimators": 50, "max_depth": 3, "verbose": -1})
    m.fit(X, y, feature_names=["a", "b", "c", "d"])
    preds = m.predict(X)
    assert preds.shape == (300,)
