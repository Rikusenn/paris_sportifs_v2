"""Préparation des données et features (sans fuite temporelle)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1]

MATCHS_FILE = DATA_DIR / "int_PL_matchs (2).parquet"
ELO_FILE = DATA_DIR / "int_elo_per_match.parquet"
ODDS_FILE = DATA_DIR / "int_odds.parquet"

BASE_FEATURES = [
    "home_attack_xg_rolling",
    "home_defence_xg_rolling",
    "home_opponent_elo_rolling",
    "away_attack_xg_rolling",
    "away_defence_xg_rolling",
    "away_opponent_elo_rolling",
    "diff_elo",
    "elo_match",
]

# Diffs home-away + ELO bruts (à la place de diff_elo / elo_match)
DELTA_FEATURES = [
    "attack_xg_diff",  # home_attack_xg_rolling - away_attack_xg_rolling
    "defence_xg_diff",  # home_defence_xg_rolling - away_defence_xg_rolling
    "opponent_elo_rolling_diff",
    "home_elo",
    "away_elo",
]

# Même idée + niveaux (utile pour O/U : 2 grosses attaques => plus de buts)
DELTA_LEVEL_FEATURES = DELTA_FEATURES + [
    "combined_attack_xg_rolling",
    "combined_defence_xg_rolling",
]

EXTENDED_FEATURES = BASE_FEATURES + [
    "home_shots_on_rolling",
    "away_shots_on_rolling",
    "home_corners_rolling",
    "away_corners_rolling",
    "home_possession_rolling",
    "away_possession_rolling",
    "combined_attack_xg_rolling",
    "combined_defence_xg_rolling",
    "xg_attack_diff",
    "market_over_implied",
    "market_under_implied",
    "market_over_edge_proxy",
]

# --- Feature sets SANS xG : utilisables sur toutes les saisons (2016+) ---

# Équivalent de "base" mais avec buts à la place du xG
GOALS_FEATURES = [
    "home_goals_for_rolling",
    "home_goals_against_rolling",
    "home_opponent_elo_rolling",
    "away_goals_for_rolling",
    "away_goals_against_rolling",
    "away_opponent_elo_rolling",
    "diff_elo",
    "elo_match",
]

# Buts + tirs (forme courte et longue) + tendance ligue
GOALS_SHOTS_FEATURES = GOALS_FEATURES + [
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

# Version compacte orientée total de buts (peu de features => moins d'overfit)
TOTALS_FEATURES = [
    "exp_total_goals_naive",
    "combined_goals_for_rolling_10",
    "combined_goals_against_rolling_10",
    "combined_shots_on_rolling",
    "combined_shots_inbox_rolling",
    "elo_match",
    "diff_elo",
    "league_goals_trend",
]

# xG + buts + tirs (2022+ seulement)
XG_FULL_FEATURES = BASE_FEATURES + [
    "home_attack_xg_rolling_10",
    "home_defence_xg_rolling_10",
    "away_attack_xg_rolling_10",
    "away_defence_xg_rolling_10",
    "exp_total_xg_naive",
    "exp_total_goals_naive",
    "home_shots_on_rolling",
    "away_shots_on_rolling",
    "home_shots_inbox_rolling",
    "away_shots_inbox_rolling",
    "league_goals_trend",
]

FEATURE_SETS: dict[str, list[str]] = {
    "base": BASE_FEATURES,
    "delta": DELTA_FEATURES,
    "delta_level": DELTA_LEVEL_FEATURES,
    "extended": EXTENDED_FEATURES,
    "goals": GOALS_FEATURES,
    "goals_shots": GOALS_SHOTS_FEATURES,
    "totals": TOTALS_FEATURES,
    "xg_full": XG_FULL_FEATURES,
}

# Feature sets qui nécessitent le xG (=> saisons 2022+ uniquement)
XG_FEATURE_SETS = {"base", "delta", "delta_level", "extended", "xg_full"}


def get_feature_list(feature_set: str) -> list[str]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"feature_set inconnu: {feature_set}. Choix: {list(FEATURE_SETS)}"
        )
    return FEATURE_SETS[feature_set]


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def load_raw(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = Path(data_dir) if data_dir else DATA_DIR
    matchs = pd.read_parquet(root / MATCHS_FILE.name)
    elo = pd.read_parquet(root / ELO_FILE.name)
    odds = pd.read_parquet(root / ODDS_FILE.name)
    odds = odds[["fixture_id", "pinnacle_over_2_5", "pinnacle_under_2_5"]].copy()
    odds["pinnacle_over_2_5"] = _to_float(odds["pinnacle_over_2_5"])
    odds["pinnacle_under_2_5"] = _to_float(odds["pinnacle_under_2_5"])
    return matchs, elo, odds


# Colonnes "par équipe" : (nom générique, colonne côté home, colonne côté away)
# Pour les stats d'attaque, home prend la colonne home_*, away la colonne away_*.
# Pour les stats de défense (ce que l'équipe concède), c'est l'inverse.
_TEAM_STAT_MAP = [
    ("attack_xg", "home_expected_goals", "away_expected_goals"),
    ("defence_xg", "away_expected_goals", "home_expected_goals"),
    ("goals_for", "home_goal", "away_goal"),
    ("goals_against", "away_goal", "home_goal"),
    ("opponent_elo", "away_elo", "home_elo"),
    ("shots_on", "home_shots_on_goal", "away_shots_on_goal"),
    ("shots_on_against", "away_shots_on_goal", "home_shots_on_goal"),
    ("shots_total", "home_total_shots", "away_total_shots"),
    ("shots_total_against", "away_total_shots", "home_total_shots"),
    ("shots_inbox", "home_shots_insidebox", "away_shots_insidebox"),
    ("corners", "home_corner_kicks", "away_corner_kicks"),
    ("possession", "home_possession_percent", "away_possession_percent"),
]

# Fenêtres EWM (span) : 5 = forme courte (existant), 10 = plus stable
ROLLING_SPANS = (5, 10)

# Colonnes rolling exposées côté match avec préfixe home_/away_
TEAM_ROLLING_COLS = [
    f"{name}_rolling{'' if span == 5 else f'_{span}'}"
    for name, _, _ in _TEAM_STAT_MAP
    for span in ROLLING_SPANS
]


def _team_long(match_with_expected: pd.DataFrame) -> pd.DataFrame:
    """Vue longue équipe × match pour calculer des rolling pré-match (shift(1))."""
    home_cols = {h: name for name, h, _ in _TEAM_STAT_MAP}
    away_cols = {a: name for name, _, a in _TEAM_STAT_MAP}

    home = match_with_expected[
        ["fixture_id", "date_fixture", "home_team_id", "season"] + list(home_cols)
    ].rename(columns={"home_team_id": "team_id", **home_cols})
    away = match_with_expected[
        ["fixture_id", "date_fixture", "away_team_id", "season"] + list(away_cols)
    ].rename(columns={"away_team_id": "team_id", **away_cols})

    team_stats = pd.concat([home, away], ignore_index=True)
    team_stats = team_stats.sort_values(["team_id", "date_fixture"])
    grp = team_stats.groupby("team_id")

    out_cols = ["fixture_id", "team_id"]
    for name, _, _ in _TEAM_STAT_MAP:
        src = team_stats[name].astype(float)
        for span in ROLLING_SPANS:
            dst = f"{name}_rolling" if span == 5 else f"{name}_rolling_{span}"
            team_stats[dst] = (
                src.groupby(team_stats["team_id"])
                .transform(lambda x, s=span: x.shift(1).ewm(span=s, min_periods=1).mean())
            )
            out_cols.append(dst)

    # Nombre de matchs déjà joués par l'équipe (fiabilité du rolling)
    team_stats["team_matches_played"] = grp.cumcount()
    out_cols.append("team_matches_played")

    return team_stats[out_cols]


def build_dataset(
    data_dir: Path | None = None,
    *,
    require_xg: bool = True,
    drop_incomplete: bool = True,
    upcoming: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construit le dataset modèle Over/Under 2.5.

    - Rolling features calculées avec shift(1) (info uniquement pré-match).
    - Les cotes Pinnacle sont converties en probabilités implicites déviggées.
    - `upcoming` (optionnel, prod) : fixtures à venir SANS stats. Colonnes
      minimales : fixture_id, date_fixture, season, id_home_team, id_away_team ;
      optionnelles : home_team, away_team, home_elo, away_elo,
      pinnacle_over_2_5, pinnacle_under_2_5. Elles reçoivent leurs features
      rolling à partir de l'historique et sont marquées `is_upcoming=True`.
    """
    matchs, elo, odds = load_raw(data_dir)
    matchs = matchs.copy()
    matchs["is_upcoming"] = False

    if upcoming is not None and len(upcoming):
        up = upcoming.copy()
        up["is_upcoming"] = True
        up["date_fixture"] = pd.to_datetime(up["date_fixture"], utc=True)
        for c in ("home_team_id", "away_team_id"):
            if c not in up.columns:
                up[c] = up["id_home_team" if c.startswith("home") else "id_away_team"]
        # on retire d'éventuels doublons déjà présents dans l'historique
        matchs = matchs[~matchs["fixture_id"].isin(up["fixture_id"])]
        matchs = pd.concat([matchs, up], ignore_index=True, sort=False)

    # ELO / cotes fournis directement dans `upcoming` priment sur les fichiers
    provided = [c for c in ("home_elo", "away_elo", "pinnacle_over_2_5", "pinnacle_under_2_5")
                if c in matchs.columns]
    df = matchs.merge(elo, on="fixture_id", how="left", suffixes=("", "_file"))
    df = df.merge(odds, on="fixture_id", how="left", suffixes=("", "_file"))
    for c in provided:
        if f"{c}_file" in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[f"{c}_file"])
            df = df.drop(columns=[f"{c}_file"])

    # Matchs non joués / en cours : pas de stats (aucun tir) ou date future.
    # NB: ne PAS filtrer sur "0-0 sans vainqueur" — l'API met is_*_winner à null
    # pour tous les nuls, donc ça supprimerait tous les vrais 0-0 (des Under).
    if drop_incomplete:
        now = pd.Timestamp.now(tz="UTC")
        no_stats = (
            df["home_total_shots"].fillna(0).eq(0)
            & df["away_total_shots"].fillna(0).eq(0)
        )
        future = df["date_fixture"] > now
        df = df.loc[~((no_stats | future) & ~df["is_upcoming"])].copy()

    df["is_over_2.5"] = (df["home_goal"] + df["away_goal"]) > 2.5
    if "is_upcoming" in df.columns:
        df["is_over_2.5"] = df["is_over_2.5"].astype("float64")
        df.loc[df["is_upcoming"].fillna(False), "is_over_2.5"] = np.nan

    if require_xg:
        df = df.dropna(subset=["home_expected_goals", "away_expected_goals"]).copy()

    team_stats = _team_long(df)

    base_cols = [
        "fixture_id",
        "date_fixture",
        "id_home_team",
        "home_team",
        "id_away_team",
        "away_team",
        "pinnacle_over_2_5",
        "pinnacle_under_2_5",
        "home_elo",
        "away_elo",
        "season",
        "is_over_2.5",
        "home_goal",
        "away_goal",
        "is_upcoming",
    ]
    pl = df[base_cols].copy()

    roll_cols = TEAM_ROLLING_COLS + ["team_matches_played"]
    home_roll = team_stats.rename(columns={c: f"home_{c}" for c in roll_cols})
    away_roll = team_stats.rename(columns={c: f"away_{c}" for c in roll_cols})

    pl = pl.merge(
        home_roll,
        left_on=["fixture_id", "id_home_team"],
        right_on=["fixture_id", "team_id"],
        how="left",
    ).drop(columns=["team_id"])
    pl = pl.merge(
        away_roll,
        left_on=["fixture_id", "id_away_team"],
        right_on=["fixture_id", "team_id"],
        how="left",
    ).drop(columns=["team_id"])

    pl["diff_elo"] = pl["home_elo"] - pl["away_elo"]
    pl["elo_match"] = (pl["home_elo"] + pl["away_elo"]) / 2.0
    pl["max_elo"] = pl[["home_elo", "away_elo"]].max(axis=1)
    pl["min_elo"] = pl[["home_elo", "away_elo"]].min(axis=1)

    # Agrégats match (niveau + écart) pour xG et pour buts/tirs
    for stem in ["attack_xg", "defence_xg", "goals_for", "goals_against",
                 "shots_on", "shots_total", "shots_inbox", "corners"]:
        for suffix in ["_rolling", "_rolling_10"]:
            h, a = f"home_{stem}{suffix}", f"away_{stem}{suffix}"
            pl[f"combined_{stem}{suffix}"] = pl[h] + pl[a]
            pl[f"{stem}_diff{suffix}"] = pl[h] - pl[a]

    # Alias historiques (utilisés par les feature sets existants)
    pl["attack_xg_diff"] = pl["attack_xg_diff_rolling"]
    pl["defence_xg_diff"] = pl["defence_xg_diff_rolling"]
    pl["xg_attack_diff"] = pl["attack_xg_diff"]
    pl["opponent_elo_rolling_diff"] = (
        pl["home_opponent_elo_rolling"] - pl["away_opponent_elo_rolling"]
    )

    # "Buts attendus" naïfs : attaque de l'un x défense de l'autre
    pl["exp_total_goals_naive"] = (
        (pl["home_goals_for_rolling"] + pl["away_goals_against_rolling"]) / 2.0
        + (pl["away_goals_for_rolling"] + pl["home_goals_against_rolling"]) / 2.0
    )
    pl["exp_total_xg_naive"] = (
        (pl["home_attack_xg_rolling"] + pl["away_defence_xg_rolling"]) / 2.0
        + (pl["away_attack_xg_rolling"] + pl["home_defence_xg_rolling"]) / 2.0
    )

    # Tendance de scoring de la ligue (moyenne des 60 derniers matchs, pré-match)
    pl = pl.sort_values("date_fixture").reset_index(drop=True)
    total_goals = (pl["home_goal"] + pl["away_goal"]).astype(float)
    pl["league_goals_trend"] = total_goals.shift(1).rolling(60, min_periods=20).mean()
    pl["league_over_trend"] = (
        pl["is_over_2.5"].astype(float).shift(1).rolling(60, min_periods=20).mean()
    )

    # Probabilités implicites déviggées (baseline marché)
    pl = pl.copy()  # défragmente après les nombreuses insertions
    over = pl["pinnacle_over_2_5"]
    under = pl["pinnacle_under_2_5"]
    inv_over = 1.0 / over
    inv_under = 1.0 / under
    vig = inv_over + inv_under
    pl["market_over_implied"] = inv_over / vig
    pl["market_under_implied"] = inv_under / vig
    pl["market_over_edge_proxy"] = pl["combined_attack_xg_rolling"] - (
        pl["market_over_implied"] * 3.0
    )

    # défragmente le DataFrame après les nombreuses insertions de colonnes
    pl = pl.sort_values("date_fixture").reset_index(drop=True).copy()
    return pl


def get_xy(
    df: pd.DataFrame,
    feature_set: str = "base",
    *,
    dropna: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    features = get_feature_list(feature_set)
    work = df.copy()
    if dropna:
        work = work.dropna(subset=features + ["is_over_2.5"])
    X = work[features].astype(float)
    y = work["is_over_2.5"].astype(int)
    return X, y, features


def temporal_split(
    df: pd.DataFrame,
    test_season_from: int = 2025,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["season"] < test_season_from].copy()
    test = df[df["season"] >= test_season_from].copy()
    return train, test


def season_folds(
    df: pd.DataFrame,
    min_train_seasons: int = 3,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Walk-forward: train sur saisons < s, test sur saison s."""
    seasons = sorted(df["season"].unique())
    folds = []
    for i, season in enumerate(seasons):
        if i < min_train_seasons:
            continue
        train_idx = df.index[df["season"] < season].to_numpy()
        test_idx = df.index[df["season"] == season].to_numpy()
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        folds.append((train_idx, test_idx, int(season)))
    return folds
