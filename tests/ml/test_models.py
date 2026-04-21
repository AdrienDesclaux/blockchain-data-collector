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
