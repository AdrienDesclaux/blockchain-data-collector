"""Markdown rendering for BacktestResult."""

from __future__ import annotations

from pathlib import Path

from gamma_exposure.ml.backtest import BacktestResult


def render_report(result: BacktestResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"# {result.symbol} — {result.target} — {result.horizon} — {result.model_name}")
    lines.append("")
    lines.append("## Config")
    lines.append(f"- period: {result.period[0]} → {result.period[1]}")
    lines.append(f"- horizon: {result.horizon} ({result.horizon_bars} bars)")
    lines.append(f"- n_samples_total: {result.n_samples_total}")
    lines.append(f"- features ({len(result.features)}): {', '.join(result.features)}")
    lines.append("")

    lines.append("## Fold metrics")
    lines.append("| fold | n_train | n_test | metrics |")
    lines.append("|-----:|--------:|-------:|:--------|")
    for f in result.folds:
        if f.skipped_reason:
            lines.append(f"| {f.fold_idx} | {f.n_train} | {f.n_test} | _skipped: {f.skipped_reason}_ |")
        else:
            cell = ", ".join(
                f"{k}={v:.3f}" for k, v in f.metrics.items() if isinstance(v, (int, float))
            )
            lines.append(f"| {f.fold_idx} | {f.n_train} | {f.n_test} | {cell} |")
    lines.append("")

    lines.append("## Aggregated")
    lines.append("| metric | mean | std |")
    lines.append("|:-------|-----:|----:|")
    for k, v in sorted(result.aggregated.items()):
        lines.append(f"| {k} | {v['mean']:.4f} | {v['std']:.4f} |")
    lines.append("")

    lines.append("## Feature importance")
    if result.feature_importances:
        lines.append("| feature | gain |")
        lines.append("|:--------|-----:|")
        for name, gain in result.feature_importances[:15]:
            lines.append(f"| {name} | {gain:.2f} |")
    else:
        lines.append("_not available for this model._")
    lines.append("")

    if result.tuned_params:
        lines.append("## Hyperparameter tuning")
        for k, v in result.tuned_params.items():
            lines.append(f"- {k}: {v}")
        if result.tuning_warning:
            lines.append(f"> WARNING: {result.tuning_warning}")
        lines.append("")

    lines.append("## Verdict")
    lines.append(result.verdict or "_n/a_")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_index(results: list[BacktestResult], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Batch index",
        "",
        "| symbol | target | horizon | model | verdict |",
        "|:---|:---|:---|:---|:---|",
    ]
    for r in results:
        lines.append(f"| {r.symbol} | {r.target} | {r.horizon} | {r.model_name} | {r.verdict} |")
    out_path.write_text("\n".join(lines), encoding="utf-8")
