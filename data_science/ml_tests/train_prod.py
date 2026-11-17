#!/usr/bin/env python3
"""Transformations + entraînement du modèle prod Over/Under 2.5.

Modèle : LogisticRegression (features standardisées)
Features : buts + tirs rolling (pas d'xG, pas de cotes)
Train : tous les matchs PL joués depuis 2016
Stratégie (à part, au scoring) : Under si min(ELO) ≤ 1750
  et p_under_modèle ≥ 1.10 × p_under_marché

Usage :
    source ../.venv/bin/activate
    cd data_science
    python -m ml_tests.train_prod
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = Path(__file__).resolve().parent / "results" / "search" / "prod_logreg_goals_shots.joblib"

FEATURES = [
    "home_goals_for_rolling",
    "home_goals_against_rolling",
    "home_opponent_elo_rolling",
    "away_goals_for_rolling",
    "away_goals_against_rolling",
    "away_opponent_elo_rolling",
    "diff_elo",
    "elo_match",
    "home_goals_for_rolling_10",
    "home_goals_against_rolling_10",
    "away_goals_for_rolling_10",
    "away_goals_against_rolling_10",
    "home_shots_on_rolling",
    "away_shots_on_rolling",
    "home_shots_on_against_rolling",
    "away_shots_on_against_rolling",
    "home_shots_inbox_rolling",
    "away_shots_inbox_rolling",
    "home_shots_total_rolling_10",
    "away_shots_total_rolling_10",
    "exp_total_goals_naive",
    "league_goals_trend",
]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matchs = pd.read_parquet(DATA_DIR / "int_PL_matchs (2).parquet")
    elo = pd.read_parquet(DATA_DIR / "int_elo_per_match.parquet")
    odds = pd.read_parquet(DATA_DIR / "int_odds.parquet")
    odds = odds[["fixture_id", "pinnacle_over_2_5", "pinnacle_under_2_5"]].copy()
    odds["pinnacle_over_2_5"] = pd.to_numeric(odds["pinnacle_over_2_5"], errors="coerce")
    odds["pinnacle_under_2_5"] = pd.to_numeric(odds["pinnacle_under_2_5"], errors="coerce")
    return matchs, elo, odds


def drop_unplayed(df: pd.DataFrame) -> pd.DataFrame:
    """Garde les vrais 0-0 (nuls). Retire matchs sans stats / date future."""
    now = pd.Timestamp.now(tz="UTC")
    no_stats = df["home_total_shots"].fillna(0).eq(0) & df["away_total_shots"].fillna(0).eq(0)
    future = df["date_fixture"] > now
    return df.loc[~(no_stats | future)].copy()


def team_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne = une équipe dans un match. Rolling EWM avec shift(1) = pré-match."""
    home = pd.DataFrame(
        {
            "fixture_id": df["fixture_id"],
            "date_fixture": df["date_fixture"],
            "team_id": df["home_team_id"],
            "goals_for": df["home_goal"],
            "goals_against": df["away_goal"],
            "opponent_elo": df["away_elo"],
            "shots_on": df["home_shots_on_goal"],
            "shots_on_against": df["away_shots_on_goal"],
            "shots_inbox": df["home_shots_insidebox"],
            "shots_total": df["home_total_shots"],
        }
    )
    away = pd.DataFrame(
        {
            "fixture_id": df["fixture_id"],
            "date_fixture": df["date_fixture"],
            "team_id": df["away_team_id"],
            "goals_for": df["away_goal"],
            "goals_against": df["home_goal"],
            "opponent_elo": df["home_elo"],
            "shots_on": df["away_shots_on_goal"],
            "shots_on_against": df["home_shots_on_goal"],
            "shots_inbox": df["away_shots_insidebox"],
            "shots_total": df["away_total_shots"],
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    long = long.sort_values(["team_id", "date_fixture"])

    src_cols = [
        "goals_for",
        "goals_against",
        "opponent_elo",
        "shots_on",
        "shots_on_against",
        "shots_inbox",
        "shots_total",
    ]
    out_cols = ["fixture_id", "team_id"]
    for col in src_cols:
        shifted = long.groupby("team_id")[col].transform(lambda s: s.shift(1))
        long[f"{col}_rolling"] = shifted.groupby(long["team_id"]).transform(
            lambda s: s.ewm(span=5, min_periods=1).mean()
        )
        long[f"{col}_rolling_10"] = shifted.groupby(long["team_id"]).transform(
            lambda s: s.ewm(span=10, min_periods=1).mean()
        )
        out_cols += [f"{col}_rolling", f"{col}_rolling_10"]
    return long[out_cols]


def build_features() -> pd.DataFrame:
    matchs, elo, odds = load_raw()
    df = matchs.merge(elo, on="fixture_id", how="left").merge(odds, on="fixture_id", how="left")
    df = drop_unplayed(df)
    df["is_over_2.5"] = (df["home_goal"] + df["away_goal"]) > 2.5

    roll = team_rolling(df)
    keep = [
        "fixture_id",
        "date_fixture",
        "season",
        "id_home_team",
        "id_away_team",
        "home_team",
        "away_team",
        "home_elo",
        "away_elo",
        "home_goal",
        "away_goal",
        "pinnacle_over_2_5",
        "pinnacle_under_2_5",
        "is_over_2.5",
    ]
    pl = df[keep].copy()

    home_r = roll.rename(columns={c: f"home_{c}" for c in roll.columns if c != "fixture_id"})
    away_r = roll.rename(columns={c: f"away_{c}" for c in roll.columns if c != "fixture_id"})
    pl = pl.merge(
        home_r, left_on=["fixture_id", "id_home_team"], right_on=["fixture_id", "home_team_id"], how="left"
    ).drop(columns=["home_team_id"])
    pl = pl.merge(
        away_r, left_on=["fixture_id", "id_away_team"], right_on=["fixture_id", "away_team_id"], how="left"
    ).drop(columns=["away_team_id"])

    pl["diff_elo"] = pl["home_elo"] - pl["away_elo"]
    pl["elo_match"] = (pl["home_elo"] + pl["away_elo"]) / 2.0
    pl["max_elo"] = pl[["home_elo", "away_elo"]].max(axis=1)
    pl["min_elo"] = pl[["home_elo", "away_elo"]].min(axis=1)

    # buts attendus naïfs : (attaque de l'un + défense de l'autre) / 2, des deux côtés
    pl["exp_total_goals_naive"] = (
        (pl["home_goals_for_rolling"] + pl["away_goals_against_rolling"]) / 2.0
        + (pl["away_goals_for_rolling"] + pl["home_goals_against_rolling"]) / 2.0
    )

    pl = pl.sort_values("date_fixture").reset_index(drop=True)
    total_goals = (pl["home_goal"] + pl["away_goal"]).astype(float)
    pl["league_goals_trend"] = total_goals.shift(1).rolling(60, min_periods=20).mean()

    over = pl["pinnacle_over_2_5"]
    under = pl["pinnacle_under_2_5"]
    vig = 1.0 / over + 1.0 / under
    pl["market_over_implied"] = (1.0 / over) / vig
    pl["market_under_implied"] = (1.0 / under) / vig
    return pl


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=3000)),
        ]
    )


def train() -> Path:
    df = build_features()
    train_df = df.dropna(subset=FEATURES + ["is_over_2.5"])
    X = train_df[FEATURES].astype(float)
    y = train_df["is_over_2.5"].astype(int)

    model = make_model()
    model.fit(X, y)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "strategy": {
                "side": "under",
                "relative_edge": 0.10,
                "elo_filter": "min_elo <= 1750",
            },
            "n_train": int(len(train_df)),
            "seasons": sorted(train_df["season"].unique().tolist()),
        },
        OUT_PATH,
    )
    print(f"Train : {len(train_df)} matchs | saisons {int(train_df.season.min())}-{int(train_df.season.max())}")
    print(f"Over rate : {y.mean():.3f}")
    print(f"Sauvegardé → {OUT_PATH}")
    return OUT_PATH


def should_bet_under(row: pd.Series, p_over: float) -> bool:
    """Règle prod gelée."""
    p_under = 1.0 - p_over
    p_mkt_under = row["market_under_implied"]
    if not np.isfinite(p_mkt_under) or p_mkt_under <= 0:
        return False
    if min(row["home_elo"], row["away_elo"]) > 1750:
        return False
    return p_under >= 1.10 * p_mkt_under


if __name__ == "__main__":
    train()
