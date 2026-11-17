#!/usr/bin/env python3
"""Backtest de stratégies de mise sélectives (Under + marge + grosses équipes).

Usage:
    source ../.venv/bin/activate
    cd data_science
    python -m ml_tests.run_strategy
    python -m ml_tests.run_strategy --feature-set base --relative-edge 0.20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml_tests.betting_strategy import (
        StrategyConfig,
        compare_strategies,
        select_bets,
        strategy_grid,
        summarize_bets,
    )
    from ml_tests.data_prep import XG_FEATURE_SETS, build_dataset, get_feature_list, season_folds, temporal_split
    from ml_tests.models import build_model_zoo
else:
    from .betting_strategy import (
        StrategyConfig,
        compare_strategies,
        select_bets,
        strategy_grid,
        summarize_bets,
    )
    from .data_prep import XG_FEATURE_SETS, build_dataset, get_feature_list, season_folds, temporal_split
    from .models import build_model_zoo

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _features(feature_set: str) -> list[str]:
    return get_feature_list(feature_set)


def _fit_predict(model, train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]):
    need = features + ["is_over_2.5", "pinnacle_over_2_5", "pinnacle_under_2_5"]
    train = train_df.dropna(subset=need)
    test = test_df.dropna(subset=need)
    if len(train) < 30 or len(test) == 0:
        return None, test.reset_index(drop=True), np.array([])
    fitted = clone(model)
    fitted.fit(train[features].astype(float), train["is_over_2.5"].astype(int))
    proba = fitted.predict_proba(test[features].astype(float))[:, 1]
    return fitted, test.reset_index(drop=True), proba


def load_or_build_model(feature_set: str, model_name: str):
    path = RESULTS_DIR / f"best_model_{feature_set}.joblib"
    if path.exists() and model_name == "auto":
        blob = joblib.load(path)
        return blob["model"], blob.get("features") or _features(feature_set), "saved:" + path.name
    name = "hist_gbm_calibrated" if model_name == "auto" else model_name
    return build_model_zoo()[name], _features(feature_set), name


def run_holdout_strategies(args) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = build_dataset(require_xg=args.feature_set in XG_FEATURE_SETS)
    model_template, features, model_label = load_or_build_model(args.feature_set, args.model)
    train_df, test_df = temporal_split(df, args.test_season_from)

    # Toujours ré-entraîner sur le train pour un backtest propre
    zoo_name = args.model if args.model != "auto" else (
        "hist_gbm_calibrated" if args.feature_set == "extended" else "knn"
    )
    model = build_model_zoo()[zoo_name]
    fitted, test, proba = _fit_predict(model, train_df, test_df, features)
    if fitted is None or len(test) == 0:
        raise RuntimeError("Holdout vide après dropna — impossible de backtester.")

    configs = strategy_grid()
    # Ajoute la config demandée en CLI si absente
    custom = StrategyConfig(
        name=f"custom_under_rel{int(args.relative_edge*100)}_maxelo_{int(args.elo_threshold)}",
        side="under",
        relative_edge=args.relative_edge,
        big_team_mode=args.big_team_mode,
        elo_threshold=args.elo_threshold,
    )
    configs = [custom] + configs

    summary, details = compare_strategies(test, proba, configs)

    # Priorité: Under + edge + grosse équipe, ROI max, avec un minimum de paris
    under_big = summary[
        summary["side"].eq("under")
        & summary["big_team_mode"].isin(["max_elo", "both", "avg", "any"])
        & (summary["n_bets"] >= max(5, args.min_bets // 3))
    ]
    if len(under_big) == 0:
        under_big = summary[summary["side"].eq("under") & (summary["n_bets"] >= 3)]
    best_name = under_big.iloc[0]["name"] if len(under_big) else summary.iloc[0]["name"]
    best_bets = details.get(best_name, pd.DataFrame())

    meta = {
        "model": zoo_name,
        "model_label": model_label,
        "feature_set": args.feature_set,
        "features": features,
        "test_season_from": args.test_season_from,
        "n_test": int(len(test)),
        "best_strategy": best_name,
    }
    return summary, best_bets, meta


def run_walkforward_strategy(args, cfg: StrategyConfig) -> pd.DataFrame:
    """Robustesse: applique UNE stratégie en walk-forward saisonnier."""
    df = build_dataset(require_xg=args.feature_set in XG_FEATURE_SETS).reset_index(drop=True)
    features = _features(args.feature_set)
    zoo_name = args.model if args.model != "auto" else (
        "hist_gbm_calibrated" if args.feature_set == "extended" else "knn"
    )
    model = build_model_zoo()[zoo_name]
    folds = season_folds(df, min_train_seasons=args.min_train_seasons)

    all_bets = []
    fold_rows = []
    for train_idx, test_idx, season in folds:
        fitted, test, proba = _fit_predict(model, df.loc[train_idx], df.loc[test_idx], features)
        if fitted is None or len(test) == 0:
            fold_rows.append({"season": season, "n_bets": 0, "roi": np.nan, "profit": 0.0, "hit_rate": np.nan})
            continue
        bets = select_bets(test, proba, cfg)
        if len(bets):
            bets = bets.copy()
            bets["test_season"] = season
            all_bets.append(bets)
        stats = summarize_bets(bets)
        stats["season"] = season
        fold_rows.append(stats)

    fold_df = pd.DataFrame(fold_rows)
    if all_bets:
        concat = pd.concat(all_bets, ignore_index=True)
        overall = summarize_bets(concat)
        overall["season"] = "ALL"
        fold_df = pd.concat([fold_df, pd.DataFrame([overall])], ignore_index=True)
        return fold_df, concat
    return fold_df, pd.DataFrame()


def _print_summary(title: str, df: pd.DataFrame, n: int = 15):
    cols = [
        "name",
        "side",
        "relative_edge",
        "big_team_mode",
        "elo_threshold",
        "n_bets",
        "hit_rate",
        "roi",
        "profit",
        "avg_odds",
        "avg_edge_rel",
        "avg_max_elo",
    ]
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    view = df[[c for c in cols if c in df.columns]].head(n)
    with pd.option_context("display.float_format", lambda x: f"{x:0.3f}"):
        print(view.to_string(index=False))


def parse_args():
    p = argparse.ArgumentParser(description="Backtest stratégies Under/edge/grosses équipes")
    # sans cotes marché pour pouvoir diverger de +20% du marché
    p.add_argument(
        "--feature-set",
        choices=["base", "delta", "delta_level", "extended", "goals", "goals_shots", "totals", "xg_full"],
        default="base",
    )
    p.add_argument("--model", default="auto", help="auto | nom du zoo (hist_gbm_calibrated, knn...)")
    p.add_argument("--test-season-from", type=int, default=2025)
    p.add_argument("--relative-edge", type=float, default=0.20, help="ex: 0.20 = +20% vs marché")
    p.add_argument("--elo-threshold", type=float, default=1900)
    p.add_argument(
        "--big-team-mode",
        choices=["max_elo", "both", "avg", "any", "none"],
        default="max_elo",
        help="max_elo: au moins une grosse équipe",
    )
    p.add_argument("--min-bets", type=int, default=15)
    p.add_argument("--min-train-seasons", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary, best_bets, meta = run_holdout_strategies(args)
    _print_summary(
        f"Holdout >= {args.test_season_from} | modèle={meta['model']} | features={args.feature_set}",
        summary,
    )

    print("\nFocus Under + marge + grosses équipes (n_bets >= {})".format(args.min_bets))
    focus = summary[
        summary["side"].eq("under")
        & summary["name"].str.contains("maxelo|both|custom|all")
        & (summary["n_bets"] >= args.min_bets)
    ].head(10)
    with pd.option_context("display.float_format", lambda x: f"{x:0.3f}"):
        print(
            focus[
                [
                    c
                    for c in [
                        "name",
                        "relative_edge",
                        "elo_threshold",
                        "big_team_mode",
                        "n_bets",
                        "hit_rate",
                        "roi",
                        "profit",
                        "avg_edge_rel",
                    ]
                    if c in focus.columns
                ]
            ].to_string(index=False)
        )

    if len(best_bets):
        print(f"\nExemples de paris ({meta['best_strategy']}) :")
        cols = [
            "date_fixture",
            "home_team",
            "away_team",
            "max_elo",
            "side",
            "p_model",
            "p_market",
            "edge_rel",
            "odds",
            "total_goals",
            "won",
            "profit",
        ]
        print(
            best_bets[cols]
            .head(12)
            .to_string(index=False, float_format=lambda x: f"{x:0.3f}")
        )

    # Walk-forward sur la stratégie custom demandée
    custom = StrategyConfig(
        name=f"under_rel{int(args.relative_edge*100)}_{args.big_team_mode}_{int(args.elo_threshold)}",
        side="under",
        relative_edge=args.relative_edge,
        big_team_mode=args.big_team_mode,
        elo_threshold=args.elo_threshold,
    )
    wf_stats, wf_bets = run_walkforward_strategy(args, custom)
    print("\n" + "=" * 90)
    print(f"Walk-forward stratégie: {custom.name}")
    print("=" * 90)
    with pd.option_context("display.float_format", lambda x: f"{x:0.3f}"):
        print(wf_stats.to_string(index=False))

    # Sauvegardes
    summary.to_csv(RESULTS_DIR / "strategy_holdout_comparison.csv", index=False)
    best_bets.to_csv(RESULTS_DIR / "strategy_best_bets_holdout.csv", index=False)
    wf_stats.to_csv(RESULTS_DIR / "strategy_walkforward_stats.csv", index=False)
    if len(wf_bets):
        wf_bets.to_csv(RESULTS_DIR / "strategy_walkforward_bets.csv", index=False)

    payload = {
        "meta": meta,
        "custom_strategy": custom.__dict__,
        "top_strategies": summary.head(10).to_dict(orient="records"),
        "walkforward": wf_stats.to_dict(orient="records"),
    }
    with open(RESULTS_DIR / "strategy_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nArtefacts -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
