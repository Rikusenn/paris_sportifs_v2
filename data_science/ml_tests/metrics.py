"""Métriques classification + évaluation vs marché des bookmakers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()) if len(y_true) else np.nan,
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["roc_auc"] = np.nan
    return out


def betting_metrics(
    y_true,
    y_prob,
    odds_over,
    odds_under,
    *,
    edge_threshold: float = 0.03,
    stake: float = 1.0,
) -> dict:
    """ROI flat-bet quand le modèle voit un edge vs cotes Pinnacle.

    edge_over = p_model - 1/odds_over
    On mise Over si edge_over > threshold, Under si edge_under > threshold.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    odds_over = np.asarray(odds_over, dtype=float)
    odds_under = np.asarray(odds_under, dtype=float)

    mask = np.isfinite(odds_over) & np.isfinite(odds_under) & (odds_over > 1) & (
        odds_under > 1
    )
    if mask.sum() == 0:
        return {
            "n_bets": 0,
            "roi": np.nan,
            "profit": 0.0,
            "hit_rate": np.nan,
            "avg_edge": np.nan,
            "clv_proxy": np.nan,
        }

    y_true = y_true[mask]
    y_prob = y_prob[mask]
    odds_over = odds_over[mask]
    odds_under = odds_under[mask]

    edge_over = y_prob - (1.0 / odds_over)
    edge_under = (1.0 - y_prob) - (1.0 / odds_under)

    bets = []
    for i in range(len(y_true)):
        if edge_over[i] >= edge_threshold and edge_over[i] >= edge_under[i]:
            won = y_true[i] == 1
            profit = stake * (odds_over[i] - 1.0) if won else -stake
            bets.append((profit, edge_over[i], won))
        elif edge_under[i] >= edge_threshold:
            won = y_true[i] == 0
            profit = stake * (odds_under[i] - 1.0) if won else -stake
            bets.append((profit, edge_under[i], won))

    if not bets:
        return {
            "n_bets": 0,
            "roi": np.nan,
            "profit": 0.0,
            "hit_rate": np.nan,
            "avg_edge": np.nan,
            "clv_proxy": float(np.mean(np.maximum(edge_over, edge_under))),
        }

    profits = np.array([b[0] for b in bets])
    edges = np.array([b[1] for b in bets])
    hits = np.array([b[2] for b in bets], dtype=float)
    return {
        "n_bets": int(len(bets)),
        "roi": float(profits.sum() / (stake * len(bets))),
        "profit": float(profits.sum()),
        "hit_rate": float(hits.mean()),
        "avg_edge": float(edges.mean()),
        "clv_proxy": float(np.mean(np.maximum(edge_over, edge_under))),
    }


def market_baseline_metrics(y_true, market_over_implied) -> dict:
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(market_over_implied, dtype=float)
    mask = np.isfinite(p)
    if mask.sum() == 0:
        return {"market_roc_auc": np.nan, "market_log_loss": np.nan, "market_brier": np.nan}
    return {
        "market_roc_auc": float(roc_auc_score(y_true[mask], p[mask]))
        if len(np.unique(y_true[mask])) > 1
        else np.nan,
        "market_log_loss": float(log_loss(y_true[mask], p[mask], labels=[0, 1])),
        "market_brier": float(brier_score_loss(y_true[mask], p[mask])),
    }


def summarize_results(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).sort_values(
        ["roc_auc", "log_loss"], ascending=[False, True]
    ).reset_index(drop=True)
