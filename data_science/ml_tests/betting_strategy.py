"""Stratégies de mise sélectives pour évaluer l'efficacité réelle du modèle.

Idée :
- ne parier que si p_modèle >> p_marché (ex. +20 % relatif)
- privilégier les Under 2.5
- cibler les matchs de grosses équipes (ELO élevé)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    name: str = "under_edge20_big"
    side: str = "under"  # under | over | both
    # p_model >= market_implied * (1 + relative_edge)
    relative_edge: float = 0.20
    # filtre optionnel d'edge absolu supplémentaire (points de %)
    min_abs_edge: float = 0.0
    # Grosses équipes via ELO
    big_team_mode: str = "max_elo"  # max_elo | both | avg | any
    elo_threshold: float = 1900.0
    stake: float = 1.0


def _market_probs(odds_over: np.ndarray, odds_under: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_o = 1.0 / odds_over
    inv_u = 1.0 / odds_under
    vig = inv_o + inv_u
    return inv_o / vig, inv_u / vig


def _is_big_match(
    home_elo: np.ndarray,
    away_elo: np.ndarray,
    *,
    mode: str,
    elo_threshold: float,
) -> np.ndarray:
    if mode == "max_elo":
        return np.maximum(home_elo, away_elo) >= elo_threshold
    if mode == "both":
        return (home_elo >= elo_threshold) & (away_elo >= elo_threshold)
    if mode == "avg":
        return ((home_elo + away_elo) / 2.0) >= elo_threshold
    if mode == "any":
        return (home_elo >= elo_threshold) | (away_elo >= elo_threshold)
    if mode == "none":
        return np.ones(len(home_elo), dtype=bool)
    raise ValueError(f"big_team_mode inconnu: {mode}")


def select_bets(
    df: pd.DataFrame,
    y_prob_over: np.ndarray,
    cfg: StrategyConfig,
) -> pd.DataFrame:
    """Retourne le détail des paris sélectionnés."""
    work = df.reset_index(drop=True).copy()
    work["p_over"] = np.asarray(y_prob_over, dtype=float)
    work["p_under"] = 1.0 - work["p_over"]

    odds_over = work["pinnacle_over_2_5"].astype(float).to_numpy()
    odds_under = work["pinnacle_under_2_5"].astype(float).to_numpy()
    mkt_over, mkt_under = _market_probs(odds_over, odds_under)
    work["mkt_over"] = mkt_over
    work["mkt_under"] = mkt_under

    valid = (
        np.isfinite(odds_over)
        & np.isfinite(odds_under)
        & (odds_over > 1)
        & (odds_under > 1)
        & np.isfinite(work["p_over"].to_numpy())
    )
    big = _is_big_match(
        work["home_elo"].to_numpy(dtype=float),
        work["away_elo"].to_numpy(dtype=float),
        mode=cfg.big_team_mode,
        elo_threshold=cfg.elo_threshold,
    )

    rows = []
    for i in np.where(valid & big)[0]:
        row = work.iloc[int(i)]
        is_over = bool(row["is_over_2.5"])
        candidates = []

        if cfg.side in {"under", "both"}:
            rel_ok = row["p_under"] >= row["mkt_under"] * (1.0 + cfg.relative_edge)
            abs_ok = (row["p_under"] - row["mkt_under"]) >= cfg.min_abs_edge
            if rel_ok and abs_ok:
                candidates.append(
                    {
                        "side": "under",
                        "p_model": float(row["p_under"]),
                        "p_market": float(row["mkt_under"]),
                        "odds": float(row["pinnacle_under_2_5"]),
                        "won": not is_over,
                    }
                )

        if cfg.side in {"over", "both"}:
            rel_ok = row["p_over"] >= row["mkt_over"] * (1.0 + cfg.relative_edge)
            abs_ok = (row["p_over"] - row["mkt_over"]) >= cfg.min_abs_edge
            if rel_ok and abs_ok:
                candidates.append(
                    {
                        "side": "over",
                        "p_model": float(row["p_over"]),
                        "p_market": float(row["mkt_over"]),
                        "odds": float(row["pinnacle_over_2_5"]),
                        "won": is_over,
                    }
                )

        if not candidates:
            continue

        # Si both, on prend le côté avec le plus gros edge relatif
        best = max(
            candidates,
            key=lambda c: c["p_model"] / c["p_market"] if c["p_market"] > 0 else 0,
        )
        profit = cfg.stake * (best["odds"] - 1.0) if best["won"] else -cfg.stake
        rows.append(
            {
                "fixture_id": int(row["fixture_id"]),
                "date_fixture": row["date_fixture"],
                "season": int(row["season"]),
                "home_team": row.get("home_team"),
                "away_team": row.get("away_team"),
                "home_elo": float(row["home_elo"]),
                "away_elo": float(row["away_elo"]),
                "max_elo": float(max(row["home_elo"], row["away_elo"])),
                "total_goals": int(row["home_goal"] + row["away_goal"]),
                "is_over_2.5": is_over,
                "side": best["side"],
                "p_model": best["p_model"],
                "p_market": best["p_market"],
                "edge_rel": best["p_model"] / best["p_market"] - 1.0,
                "edge_abs": best["p_model"] - best["p_market"],
                "odds": best["odds"],
                "won": best["won"],
                "profit": float(profit),
                "strategy": cfg.name,
            }
        )

    return pd.DataFrame(rows)


def summarize_bets(bets: pd.DataFrame, stake: float = 1.0) -> dict:
    if bets is None or len(bets) == 0:
        return {
            "n_bets": 0,
            "roi": np.nan,
            "profit": 0.0,
            "hit_rate": np.nan,
            "avg_odds": np.nan,
            "avg_edge_rel": np.nan,
            "avg_edge_abs": np.nan,
            "avg_max_elo": np.nan,
            "profit_factor": np.nan,
        }

    profit = float(bets["profit"].sum())
    n = int(len(bets))
    hit = float(bets["won"].mean())
    # profit factor = gains / |pertes|
    wins = bets.loc[bets["profit"] > 0, "profit"].sum()
    losses = -bets.loc[bets["profit"] < 0, "profit"].sum()
    return {
        "n_bets": n,
        "roi": profit / (stake * n),
        "profit": profit,
        "hit_rate": hit,
        "avg_odds": float(bets["odds"].mean()),
        "avg_edge_rel": float(bets["edge_rel"].mean()),
        "avg_edge_abs": float(bets["edge_abs"].mean()),
        "avg_max_elo": float(bets["max_elo"].mean()),
        "profit_factor": float(wins / losses) if losses > 0 else np.inf,
    }


def strategy_grid() -> list[StrategyConfig]:
    """Grille de stratégies autour de l'idée Under + marge + grosses équipes."""
    configs: list[StrategyConfig] = []

    # Baseline: under partout, edge 20%
    configs.append(
        StrategyConfig(
            name="under_rel20_all",
            side="under",
            relative_edge=0.20,
            big_team_mode="none",
            elo_threshold=0,
        )
    )

    # Under + grosses équipes (variantes ELO)
    for thr in [1850, 1900, 1950, 2000]:
        configs.append(
            StrategyConfig(
                name=f"under_rel20_maxelo_{thr}",
                side="under",
                relative_edge=0.20,
                big_team_mode="max_elo",
                elo_threshold=float(thr),
            )
        )
        configs.append(
            StrategyConfig(
                name=f"under_rel20_both_{thr}",
                side="under",
                relative_edge=0.20,
                big_team_mode="both",
                elo_threshold=float(thr),
            )
        )

    # Sensibilité au seuil d'edge (under + max elo 1900)
    for edge in [0.10, 0.15, 0.20, 0.25, 0.30]:
        configs.append(
            StrategyConfig(
                name=f"under_rel{int(edge*100)}_maxelo_1900",
                side="under",
                relative_edge=edge,
                big_team_mode="max_elo",
                elo_threshold=1900,
            )
        )

    # Comparaison over vs under (même filtre)
    configs.append(
        StrategyConfig(
            name="over_rel20_maxelo_1900",
            side="over",
            relative_edge=0.20,
            big_team_mode="max_elo",
            elo_threshold=1900,
        )
    )
    configs.append(
        StrategyConfig(
            name="both_rel20_maxelo_1900",
            side="both",
            relative_edge=0.20,
            big_team_mode="max_elo",
            elo_threshold=1900,
        )
    )

    # Edge relatif 20% + edge absolu min 5pts
    configs.append(
        StrategyConfig(
            name="under_rel20_abs5_maxelo_1900",
            side="under",
            relative_edge=0.20,
            min_abs_edge=0.05,
            big_team_mode="max_elo",
            elo_threshold=1900,
        )
    )

    return configs


def compare_strategies(
    df: pd.DataFrame,
    y_prob_over: np.ndarray,
    configs: list[StrategyConfig] | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    configs = configs or strategy_grid()
    summaries = []
    details: dict[str, pd.DataFrame] = {}
    for cfg in configs:
        bets = select_bets(df, y_prob_over, cfg)
        details[cfg.name] = bets
        row = summarize_bets(bets, stake=cfg.stake)
        row.update(asdict(cfg))
        summaries.append(row)

    summary_df = pd.DataFrame(summaries).sort_values(
        ["roi", "profit", "n_bets"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return summary_df, details
