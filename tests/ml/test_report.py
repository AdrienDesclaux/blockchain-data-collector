from datetime import UTC, datetime
from pathlib import Path

from gamma_exposure.ml.backtest import BacktestResult, FoldResult
from gamma_exposure.ml.report import render_report


def _toy_result() -> BacktestResult:
    folds = [
        FoldResult(fold_idx=0, n_train=1000, n_test=200, metrics={"accuracy": 0.42, "macro_f1": 0.4}),
        FoldResult(fold_idx=1, n_train=1200, n_test=200, metrics={"accuracy": 0.46, "macro_f1": 0.44}),
    ]
    return BacktestResult(
        symbol="BTC",
        target="direction",
        horizon="2h",
        horizon_bars=24,
        model_name="lightgbm",
        period=(datetime(2026, 4, 1, tzinfo=UTC), datetime(2026, 4, 14, tzinfo=UTC)),
        folds=folds,
        aggregated={"accuracy": {"mean": 0.44, "std": 0.02}, "macro_f1": {"mean": 0.42, "std": 0.02}},
        feature_importances=[("dist_call_wall", 123.4), ("total_gex", 98.0)],
        n_samples_total=4000,
        features=["dist_call_wall", "total_gex"],
        verdict="accuracy=0.440 +/- 0.020",
    )


def test_render_writes_markdown(tmp_path: Path):
    out = tmp_path / "report.md"
    render_report(_toy_result(), out)
    text = out.read_text(encoding="utf-8")
    for needle in [
        "# BTC — direction — 2h — lightgbm",
        "## Config",
        "## Fold metrics",
        "## Aggregated",
        "## Feature importance",
        "## Verdict",
    ]:
        assert needle in text, needle
