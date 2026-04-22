"""CLI: `python -m gamma_exposure.ml <command>`."""

from __future__ import annotations

import argparse
import itertools
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gamma_exposure.ml.backtest import (
    CLASSIFICATION_TARGETS,
    REGRESSION_TARGETS,
    run_backtest,
)
from gamma_exposure.ml.config import load_config
from gamma_exposure.ml.dataset import load_panel
from gamma_exposure.ml.report import render_index, render_report

ALL_TARGETS = sorted(CLASSIFICATION_TARGETS | REGRESSION_TARGETS)
ALL_MODELS = ("naive", "gex_sign", "linear", "lightgbm")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gamma_exposure.ml")
    sub = p.add_subparsers(dest="cmd", required=True)

    bt = sub.add_parser("backtest", help="run a single backtest")
    bt.add_argument("--symbol", required=True)
    bt.add_argument("--target", required=True, choices=ALL_TARGETS)
    bt.add_argument("--horizon", required=True)
    bt.add_argument("--model", required=True, choices=ALL_MODELS)
    bt.add_argument("--config", default="configs/ml/default.yaml")
    bt.add_argument("--start")
    bt.add_argument("--end")
    bt.add_argument("--tune", action="store_true")
    bt.add_argument("--n-trials", type=int, default=None)
    bt.add_argument("--out-dir", default=None)

    ba = sub.add_parser("backtest-all", help="batch over the full matrix")
    ba.add_argument("--config", default="configs/ml/default.yaml")
    ba.add_argument("--symbols", nargs="+", default=None)
    ba.add_argument("--tune", action="store_true")
    ba.add_argument("--n-trials", type=int, default=None)

    ins = sub.add_parser("inspect-data", help="report coverage and gaps")
    ins.add_argument("--symbol", required=True)
    ins.add_argument("--config", default="configs/ml/default.yaml")

    return p.parse_args(argv)


def _parse_dt(s: str | None) -> datetime | None:
    if s is None:
        return None
    return datetime.fromisoformat(s).replace(tzinfo=UTC) if "T" not in s else datetime.fromisoformat(s)


def _out_dir_for_today(cfg_out: Path, override: str | None) -> Path:
    base = Path(override) if override else cfg_out / datetime.now(UTC).strftime("%Y-%m-%d")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _cmd_backtest(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    out_dir = _out_dir_for_today(cfg.report.out_dir, args.out_dir)
    result = run_backtest(
        cfg=cfg,
        symbol=args.symbol,
        target=args.target,
        horizon=args.horizon,
        model_name=args.model,
        start=_parse_dt(args.start),
        end=_parse_dt(args.end),
        tune=args.tune,
        n_trials=args.n_trials,
        study_dir=Path(".ml_cache/optuna") if args.tune else None,
    )
    path = out_dir / f"{args.symbol}-{args.target}-{args.horizon}-{args.model}.md"
    render_report(result, path)
    print(f"wrote {path}")
    return 0


def _cmd_backtest_all(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    symbols = args.symbols or cfg.data.symbols
    horizons = list(cfg.labels.horizons.keys())
    targets = ALL_TARGETS
    models = ALL_MODELS
    out_dir = _out_dir_for_today(cfg.report.out_dir, None)

    results = []
    for symbol, target, horizon, model in itertools.product(symbols, targets, horizons, models):
        if target in REGRESSION_TARGETS and model == "gex_sign":
            continue
        try:
            result = run_backtest(
                cfg=cfg, symbol=symbol, target=target, horizon=horizon, model_name=model,
                tune=args.tune, n_trials=args.n_trials,
                study_dir=Path(".ml_cache/optuna") if args.tune else None,
            )
        except Exception as exc:
            print(f"FAIL {symbol}-{target}-{horizon}-{model}: {exc}", file=sys.stderr)
            continue
        path = out_dir / f"{symbol}-{target}-{horizon}-{model}.md"
        render_report(result, path)
        results.append(result)
        print(f"wrote {path}")

    render_index(results, out_dir / "index.md")
    print(f"wrote {out_dir / 'index.md'}")
    return 0


def _cmd_inspect_data(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    panel = load_panel(
        root=cfg.data.root,
        symbol=args.symbol,
        start=datetime(1970, 1, 1, tzinfo=UTC),
        end=datetime(2999, 12, 31, tzinfo=UTC),
    )
    print(f"symbol: {args.symbol}")
    print(f"rows:   {panel.height}")
    if panel.height > 0:
        print(f"range:  {panel['ts'].min()} -> {panel['ts'].max()}")
        diffs = panel["ts"].diff().drop_nulls()
        five_min = timedelta(minutes=5)
        print(f"gaps > 5min: {(diffs > five_min).sum()}")
    return 0


def cli(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    if args.cmd == "backtest":
        return _cmd_backtest(args)
    if args.cmd == "backtest-all":
        return _cmd_backtest_all(args)
    if args.cmd == "inspect-data":
        return _cmd_inspect_data(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(cli())
