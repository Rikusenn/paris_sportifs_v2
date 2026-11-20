#!/usr/bin/env python3
"""Lance les tests de modèles Over/Under 2.5 et sélectionne le plus performant.

Usage (depuis data_science, avec le venv du projet) :
    source ../.venv/bin/activate
    python -m ml_tests.run_tests
    python -m ml_tests.run_tests --feature-set extended
    python -m ml_tests.run_tests --feature-set both --skip-tuning
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Permet `python ml_tests/run_tests.py` aussi bien que `python -m ml_tests.run_tests`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml_tests.data_prep import build_dataset
    from ml_tests.experiment import (
        ExperimentConfig,
        run_holdout_benchmark,
        run_walk_forward,
        save_artifacts,
        train_final_model,
        tune_hist_gbm,
    )
else:
    from .data_prep import build_dataset
    from .experiment import (
        ExperimentConfig,
        run_holdout_benchmark,
        run_walk_forward,
        save_artifacts,
        train_final_model,
        tune_hist_gbm,
    )


def _print_df(title: str, df: pd.DataFrame, cols: list[str] | None = None, n: int = 12):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    view = df if cols is None else df[[c for c in cols if c in df.columns]]
    print(view.head(n).to_string(index=False))


def run_for_feature_set(feature_set: str, args) -> dict:
    cfg = ExperimentConfig(
        feature_set=feature_set,
        test_season_from=args.test_season_from,
        edge_threshold=args.edge_threshold,
        min_train_seasons=args.min_train_seasons,
    )
    print(f"\n>>> Feature set: {feature_set}")

    holdout = run_holdout_benchmark(cfg)
    _print_df(
        f"Holdout (train < {cfg.test_season_from})",
        holdout,
        [
            "model",
            "roc_auc",
            "log_loss",
            "brier",
            "accuracy",
            "roi",
            "n_bets",
            "market_roc_auc",
            "market_log_loss",
        ],
    )

    wf = run_walk_forward(cfg)
    wf_mean = wf[wf["split"] == "wf_mean"].sort_values(
        ["roc_auc", "log_loss"], ascending=[False, True]
    )
    _print_df(
        "Walk-forward (moyenne des saisons)",
        wf_mean,
        ["model", "roc_auc", "log_loss", "brier", "accuracy", "roi", "profit", "n_bets"],
    )

    best_tune: dict = {}
    tune_rank = pd.DataFrame()
    if not args.skip_tuning:
        print("\nTuning HistGradientBoosting (walk-forward)...")
        best_tune, tune_rank = tune_hist_gbm(cfg)
        print("Meilleurs hyperparamètres:", best_tune.get("params"))
        print(
            f"AUC={best_tune.get('mean_roc_auc'):.4f} | "
            f"log_loss={best_tune.get('mean_log_loss'):.4f}"
        )

    # Choix du modèle final : meilleur en walk-forward mean, sinon holdout
    if len(wf_mean):
        best_name = wf_mean.iloc[0]["model"]
        best_auc = float(wf_mean.iloc[0]["roc_auc"])
    else:
        best_name = holdout.iloc[0]["model"]
        best_auc = float(holdout.iloc[0]["roc_auc"])

    use_tuned = (
        best_tune
        and best_tune.get("mean_roc_auc") is not None
        and best_tune["mean_roc_auc"] >= best_auc - 1e-6
    )
    final_name = "hist_gbm" if use_tuned else best_name
    params = best_tune.get("params") if use_tuned else None

    model, final_metrics, features = train_final_model(
        cfg, model_name=final_name, params=params
    )
    print(
        f"\nModèle final [{feature_set}]: {final_name}"
        + (f" (tuned)" if params else "")
    )
    print(
        "Holdout final | "
        f"AUC={final_metrics['roc_auc']:.4f} | "
        f"log_loss={final_metrics['log_loss']:.4f} | "
        f"acc={final_metrics['accuracy']:.4f} | "
        f"ROI={final_metrics['roi']} | "
        f"n_bets={final_metrics['n_bets']} | "
        f"market_AUC={final_metrics.get('market_roc_auc')}"
    )

    out_dir = save_artifacts(
        holdout=holdout,
        walk_forward=wf,
        best_tune=best_tune,
        tune_rank=tune_rank if len(tune_rank) else pd.DataFrame(),
        final_metrics=final_metrics,
        model=model,
        features=features,
        cfg=cfg,
    )

    return {
        "feature_set": feature_set,
        "best_walk_forward_model": best_name,
        "final_model": final_name,
        "final_auc": final_metrics["roc_auc"],
        "final_log_loss": final_metrics["log_loss"],
        "final_roi": final_metrics["roi"],
        "market_auc": final_metrics.get("market_roc_auc"),
        "results_dir": str(out_dir),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Tests ML Over/Under 2.5")
    p.add_argument(
        "--feature-set",
        choices=["base", "delta", "delta_level", "extended", "goals", "goals_shots", "totals", "xg_full", "both", "all"],
        default="both",
        help="base | delta (diffs+elo bruts) | delta_level | extended | both | all",
    )
    p.add_argument("--test-season-from", type=int, default=2025)
    p.add_argument("--edge-threshold", type=float, default=0.03)
    p.add_argument("--min-train-seasons", type=int, default=3)
    p.add_argument("--skip-tuning", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    df = build_dataset()
    print(
        f"Dataset: {len(df)} matchs | saisons={sorted(df['season'].unique())} | "
        f"over_rate={df['is_over_2.5'].mean():.3f}"
    )

    if args.feature_set == "both":
        sets = ["base", "extended"]
    elif args.feature_set == "all":
        sets = ["base", "delta", "delta_level", "extended"]
    else:
        sets = [args.feature_set]
    summaries = [run_for_feature_set(fs, args) for fs in sets]

    print("\n" + "#" * 80)
    print("SYNTHÈSE")
    print("#" * 80)
    for s in summaries:
        print(
            f"- {s['feature_set']}: final={s['final_model']} | "
            f"AUC={s['final_auc']:.4f} | log_loss={s['final_log_loss']:.4f} | "
            f"ROI={s['final_roi']} | market_AUC={s['market_auc']} | "
            f"best_wf={s['best_walk_forward_model']}"
        )

    # Conserve le meilleur modèle global (AUC holdout)
    best = max(summaries, key=lambda s: s["final_auc"])
    src = Path(best["results_dir"]) / f"best_model_{best['feature_set']}.joblib"
    dst = Path(best["results_dir"]) / "best_model.joblib"
    if src.exists():
        dst.write_bytes(src.read_bytes())
        print(
            f"\nMeilleur global: {best['final_model']} [{best['feature_set']}] "
            f"AUC={best['final_auc']:.4f} -> {dst}"
        )
    print(f"Artefacts: {summaries[0]['results_dir']}")


if __name__ == "__main__":
    main()
