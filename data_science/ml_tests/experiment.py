"""Moteur d'expérimentation : walk-forward + holdout saison + tuning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import ParameterGrid

from .data_prep import (
    XG_FEATURE_SETS,
    build_dataset,
    get_feature_list,
    season_folds,
    temporal_split,
)
from .metrics import (
    betting_metrics,
    classification_metrics,
    market_baseline_metrics,
    summarize_results,
)
from .models import build_model_zoo, tuned_hist_gbm_grid

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class ExperimentConfig:
    feature_set: str = "base"  # base | delta | delta_level | extended
    test_season_from: int = 2025
    edge_threshold: float = 0.03
    random_state: int = 42
    # Avec xG dispo surtout depuis ~2022, 2 saisons de train suffisent pour plus de folds
    min_train_seasons: int = 2


def _feature_list(feature_set: str) -> list[str]:
    return get_feature_list(feature_set)


def _safe_predict_proba(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    # fallback rare
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(X).astype(float)


def evaluate_split(
    model,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    *,
    edge_threshold: float,
) -> dict:
    train = train_df.dropna(subset=features + ["is_over_2.5"])
    test = test_df.dropna(subset=features + ["is_over_2.5"])
    if len(train) < 50 or len(test) < 10:
        return {"n_train": len(train), "n_test": len(test), "skipped": True}

    X_train = train[features].astype(float)
    y_train = train["is_over_2.5"].astype(int)
    X_test = test[features].astype(float)
    y_test = test["is_over_2.5"].astype(int)

    fitted = clone(model)
    fitted.fit(X_train, y_train)
    y_prob = _safe_predict_proba(fitted, X_test)

    metrics = classification_metrics(y_test, y_prob)
    metrics.update(
        betting_metrics(
            y_test,
            y_prob,
            test["pinnacle_over_2_5"],
            test["pinnacle_under_2_5"],
            edge_threshold=edge_threshold,
        )
    )
    metrics.update(
        market_baseline_metrics(y_test, test.get("market_over_implied"))
    )
    metrics["n_train"] = int(len(train))
    metrics["n_test"] = int(len(test))
    metrics["skipped"] = False
    metrics["model_obj"] = fitted
    metrics["y_prob"] = y_prob
    metrics["test_index"] = test.index.to_numpy()
    return metrics


def run_holdout_benchmark(cfg: ExperimentConfig) -> pd.DataFrame:
    df = build_dataset(require_xg=cfg.feature_set in XG_FEATURE_SETS)
    features = _feature_list(cfg.feature_set)
    train_df, test_df = temporal_split(df, cfg.test_season_from)
    zoo = build_model_zoo(cfg.random_state)

    rows = []
    for name, model in zoo.items():
        res = evaluate_split(
            model,
            train_df,
            test_df,
            features,
            edge_threshold=cfg.edge_threshold,
        )
        if res.get("skipped"):
            continue
        rows.append(
            {
                "model": name,
                "feature_set": cfg.feature_set,
                "split": f"holdout>={cfg.test_season_from}",
                **{k: v for k, v in res.items() if k not in {"model_obj", "y_prob", "test_index"}},
            }
        )
    return summarize_results(rows)


def run_walk_forward(cfg: ExperimentConfig) -> pd.DataFrame:
    df = build_dataset(require_xg=cfg.feature_set in XG_FEATURE_SETS).reset_index(drop=True)
    features = _feature_list(cfg.feature_set)
    zoo = build_model_zoo(cfg.random_state)
    folds = season_folds(df, min_train_seasons=cfg.min_train_seasons)

    rows = []
    for name, model in zoo.items():
        fold_metrics = []
        for train_idx, test_idx, season in folds:
            res = evaluate_split(
                model,
                df.loc[train_idx],
                df.loc[test_idx],
                features,
                edge_threshold=cfg.edge_threshold,
            )
            if res.get("skipped"):
                continue
            fold_metrics.append(res)
            rows.append(
                {
                    "model": name,
                    "feature_set": cfg.feature_set,
                    "split": f"wf_season_{season}",
                    "season": season,
                    **{
                        k: v
                        for k, v in res.items()
                        if k not in {"model_obj", "y_prob", "test_index"}
                    },
                }
            )

        if fold_metrics:
            avg = {
                "model": name,
                "feature_set": cfg.feature_set,
                "split": "wf_mean",
                "season": np.nan,
                "accuracy": float(np.nanmean([m["accuracy"] for m in fold_metrics])),
                "f1": float(np.nanmean([m["f1"] for m in fold_metrics])),
                "brier": float(np.nanmean([m["brier"] for m in fold_metrics])),
                "log_loss": float(np.nanmean([m["log_loss"] for m in fold_metrics])),
                "roc_auc": float(np.nanmean([m["roc_auc"] for m in fold_metrics])),
                "n_bets": int(np.nansum([m["n_bets"] for m in fold_metrics])),
                "roi": float(np.nanmean([m["roi"] for m in fold_metrics])),
                "profit": float(np.nansum([m["profit"] for m in fold_metrics])),
                "hit_rate": float(np.nanmean([m["hit_rate"] for m in fold_metrics])),
                "market_roc_auc": float(
                    np.nanmean([m["market_roc_auc"] for m in fold_metrics])
                ),
                "market_log_loss": float(
                    np.nanmean([m["market_log_loss"] for m in fold_metrics])
                ),
                "n_train": int(np.nanmean([m["n_train"] for m in fold_metrics])),
                "n_test": int(np.nansum([m["n_test"] for m in fold_metrics])),
                "skipped": False,
            }
            rows.append(avg)

    return pd.DataFrame(rows)


def tune_hist_gbm(cfg: ExperimentConfig) -> tuple[dict, pd.DataFrame]:
    """Grid search walk-forward sur HistGradientBoosting."""
    df = build_dataset(require_xg=cfg.feature_set in XG_FEATURE_SETS).reset_index(drop=True)
    features = _feature_list(cfg.feature_set)
    folds = season_folds(df, min_train_seasons=cfg.min_train_seasons)
    grid = list(ParameterGrid(tuned_hist_gbm_grid()))

    best = None
    records = []
    for params in grid:
        fold_aucs = []
        fold_ll = []
        for train_idx, test_idx, _season in folds:
            model = HistGradientBoostingClassifier(
                random_state=cfg.random_state, **params
            )
            res = evaluate_split(
                model,
                df.loc[train_idx],
                df.loc[test_idx],
                features,
                edge_threshold=cfg.edge_threshold,
            )
            if res.get("skipped"):
                continue
            fold_aucs.append(res["roc_auc"])
            fold_ll.append(res["log_loss"])
        if not fold_aucs:
            continue
        score = {
            "params": params,
            "mean_roc_auc": float(np.mean(fold_aucs)),
            "mean_log_loss": float(np.mean(fold_ll)),
            "n_folds": len(fold_aucs),
        }
        records.append(score)
        if best is None or (
            score["mean_roc_auc"],
            -score["mean_log_loss"],
        ) > (best["mean_roc_auc"], -best["mean_log_loss"]):
            best = score

    ranking = pd.DataFrame(records).sort_values(
        ["mean_roc_auc", "mean_log_loss"], ascending=[False, True]
    )
    return best or {}, ranking


def train_final_model(cfg: ExperimentConfig, model_name: str = "hist_gbm", params: dict | None = None):
    df = build_dataset(require_xg=cfg.feature_set in XG_FEATURE_SETS)
    features = _feature_list(cfg.feature_set)
    train_df, test_df = temporal_split(df, cfg.test_season_from)

    if model_name == "hist_gbm" and params:
        model = HistGradientBoostingClassifier(random_state=cfg.random_state, **params)
    else:
        model = build_model_zoo(cfg.random_state)[model_name]

    res = evaluate_split(
        model,
        train_df,
        test_df,
        features,
        edge_threshold=cfg.edge_threshold,
    )
    return res["model_obj"], res, features


def save_artifacts(
    holdout: pd.DataFrame,
    walk_forward: pd.DataFrame,
    best_tune: dict,
    tune_rank: pd.DataFrame,
    final_metrics: dict,
    model,
    features: list[str],
    cfg: ExperimentConfig,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{cfg.feature_set}"
    holdout.to_csv(RESULTS_DIR / f"holdout_benchmark{suffix}.csv", index=False)
    walk_forward.to_csv(RESULTS_DIR / f"walk_forward{suffix}.csv", index=False)
    if len(tune_rank):
        tune_rank.to_csv(RESULTS_DIR / f"hist_gbm_tuning{suffix}.csv", index=False)

    clean_final = {
        k: (float(v) if isinstance(v, (np.floating, float)) else v)
        for k, v in final_metrics.items()
        if k not in {"model_obj", "y_prob", "test_index"}
    }
    summary = {
        "config": asdict(cfg),
        "features": features,
        "best_tune": {
            "params": best_tune.get("params"),
            "mean_roc_auc": best_tune.get("mean_roc_auc"),
            "mean_log_loss": best_tune.get("mean_log_loss"),
        },
        "final_holdout_metrics": clean_final,
        "top_holdout": holdout.head(5).to_dict(orient="records"),
        "top_walk_forward_mean": walk_forward[walk_forward["split"] == "wf_mean"]
        .sort_values(["roc_auc", "log_loss"], ascending=[False, True])
        .head(5)
        .to_dict(orient="records"),
    }
    with open(RESULTS_DIR / f"summary{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    joblib.dump(
        {"model": model, "features": features, "config": asdict(cfg)},
        RESULTS_DIR / f"best_model{suffix}.joblib",
    )
    return RESULTS_DIR
