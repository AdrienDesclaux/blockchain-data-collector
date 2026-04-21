"""Walk-forward cross-validation with purge and embargo.

- Divide the tail of the sample into `n_folds` equal consecutive test blocks.
- Train set = expanding window of everything before the test block, minus:
    * samples whose forward label would fall inside the test window (purge)
    * samples within `embargo_bars` right before the test block (embargo lead)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    train_idx: np.ndarray
    test_idx: np.ndarray


def walk_forward_purged(
    *,
    n_samples: int,
    n_folds: int,
    embargo_bars: int,
    horizon_bars: int,
    min_train_bars: int,
) -> list[Fold]:
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if embargo_bars < 0 or horizon_bars < 0:
        raise ValueError("embargo_bars and horizon_bars must be non-negative")

    test_region_start = n_samples // 2
    test_region = n_samples - test_region_start
    block = test_region // n_folds
    if block <= 0:
        return []

    folds: list[Fold] = []
    for k in range(n_folds):
        t_start = test_region_start + k * block
        t_end = t_start + block - 1 if k < n_folds - 1 else n_samples - 1
        test_idx = np.arange(t_start, t_end + 1)

        max_train_end = t_start - embargo_bars - horizon_bars - 1
        if max_train_end < 0:
            continue
        train_idx = np.arange(0, max_train_end + 1)
        if train_idx.size < min_train_bars:
            continue
        folds.append(Fold(train_idx=train_idx, test_idx=test_idx))

    return folds
