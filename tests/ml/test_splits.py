import numpy as np
import pytest

from gamma_exposure.ml.splits import Fold, walk_forward_purged


def test_returns_expected_number_of_folds():
    n = 2000
    folds = walk_forward_purged(
        n_samples=n, n_folds=5, embargo_bars=100, horizon_bars=24, min_train_bars=200
    )
    assert len(folds) == 5
    for f in folds:
        assert isinstance(f, Fold)
        assert f.train_idx.size > 0
        assert f.test_idx.size > 0


@pytest.mark.parametrize("horizon", [6, 24, 96, 288])
def test_purge_and_embargo_respected(horizon):
    n = 3000
    embargo = 100
    folds = walk_forward_purged(
        n_samples=n, n_folds=5, embargo_bars=embargo, horizon_bars=horizon, min_train_bars=200
    )
    for f in folds:
        test_start = int(f.test_idx.min())
        test_end = int(f.test_idx.max())
        forbidden_low = test_start - horizon
        forbidden_high = test_end + horizon + embargo
        in_forbidden = (f.train_idx >= forbidden_low) & (f.train_idx <= forbidden_high)
        assert not in_forbidden.any(), (
            f"leakage in horizon={horizon}: {f.train_idx[in_forbidden]} inside "
            f"[{forbidden_low}, {forbidden_high}]"
        )


def test_train_is_expanding():
    folds = walk_forward_purged(
        n_samples=2000, n_folds=5, embargo_bars=50, horizon_bars=24, min_train_bars=100
    )
    sizes = [f.train_idx.size for f in folds]
    assert sizes == sorted(sizes)


def test_skips_folds_below_min_train():
    folds = walk_forward_purged(
        n_samples=300, n_folds=5, embargo_bars=50, horizon_bars=24, min_train_bars=1000
    )
    assert folds == []
