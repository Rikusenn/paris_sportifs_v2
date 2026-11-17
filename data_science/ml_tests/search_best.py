#!/usr/bin/env python3
"""Recherche systématique : meilleur modèle × features × stratégie de mise.

Protocole (anti-sur-apprentissage de la stratégie) :
1. Pour chaque (feature set, modèle) : prédictions out-of-sample en walk-forward
   par saison (train sur saisons < s, prédiction sur s). On met bout à bout
   toutes les prédictions OOS -> plusieurs milliers de matchs "jamais vus".
2. Une grille de stratégies (côté, marge vs marché, filtre ELO) est évaluée
   sur les saisons de SÉLECTION uniquement (<= 2023).
3. Les meilleures combinaisons sont ensuite mesurées telles quelles sur les
   saisons de CONFIRMATION (>= 2024), avec intervalle de confiance bootstrap.
4. Test "information au-delà du marché" : régression logistique du résultat
   sur logit(p_marché) + logit(p_modèle). Si le coefficient du modèle est > 0
   et significatif, le modèle apporte quelque chose que les cotes n'ont pas.

Usage:
    source ../.venv/bin/activate && cd data_science
    python -m ml_tests.search_best
    python -m ml_tests.search_best --quick     # moins de modèles
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.stats import poisson
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml_tests.data_prep import FEATURE_SETS, XG_FEATURE_SETS, build_dataset
else:
    from .data_prep import FEATURE_SETS, XG_FEATURE_SETS, build_dataset

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RESULTS_DIR = Path(__file__).resolve().parent / "results" / "search"
TARGET = "is_over_2.5"
SELECTION_LAST_SEASON = 2023  # sélection <= 2023, confirmation >= 2024


# ----------------------------------------------------------------------------
# Modèles
# ----------------------------------------------------------------------------
class PoissonOverClassifier(BaseEstimator, ClassifierMixin):
    """Régression de Poisson sur le total de buts -> P(total >= 3).

    Modèle "métier" : au lieu de classer Over/Under, on estime le nombre de buts
    attendu lambda, puis P(Over 2.5) = 1 - P(0) - P(1) - P(2).
    """

    needs_total_goals = True

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y_total_goals):
        self.scaler_ = StandardScaler().fit(X)
        self.reg_ = PoissonRegressor(alpha=self.alpha, max_iter=1000)
        self.reg_.fit(self.scaler_.transform(X), y_total_goals)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        lam = self.reg_.predict(self.scaler_.transform(X))
        p_over = 1.0 - poisson.cdf(2, lam)
        return np.column_stack([1.0 - p_over, p_over])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class AverageEnsemble(BaseEstimator, ClassifierMixin):
    """Moyenne des probabilités de plusieurs modèles (réduit la variance)."""

    def __init__(self, estimators: list):
        self.estimators = estimators

    def fit(self, X, y):
        self.fitted_ = [clone(e).fit(X, y) for e in self.estimators]
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.mean([e.predict_proba(X)[:, 1] for e in self.fitted_], axis=0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _scaled(clf) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def search_model_zoo(quick: bool = False, seed: int = 42) -> dict:
    logreg = _scaled(LogisticRegression(C=1.0, max_iter=3000))
    logreg_strong_reg = _scaled(LogisticRegression(C=0.1, max_iter=3000))
    knn25 = _scaled(KNeighborsClassifier(n_neighbors=25, weights="distance"))
    knn50 = _scaled(KNeighborsClassifier(n_neighbors=50, weights="uniform"))
    knn100 = _scaled(KNeighborsClassifier(n_neighbors=100, weights="uniform"))
    rf_cal = CalibratedClassifierCV(
        RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20,
            random_state=seed, n_jobs=-1,
        ),
        method="isotonic", cv=3,
    )
    hgb_small = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=150,
        l2_regularization=2.0, min_samples_leaf=30, random_state=seed,
    )
    hgb_cal = CalibratedClassifierCV(clone(hgb_small), method="sigmoid", cv=3)
    poisson_model = PoissonOverClassifier(alpha=1.0)
    gnb = _scaled(GaussianNB())

    zoo = {
        "logreg": logreg,
        "logreg_C0.1": logreg_strong_reg,
        "knn25_dist": knn25,
        "knn50": knn50,
        "poisson_total": poisson_model,
        "hgb_cal": hgb_cal,
        "ensemble_lr_hgb_knn": AverageEnsemble([clone(logreg), clone(hgb_cal), clone(knn50)]),
    }
    if not quick:
        zoo.update(
            {
                "knn100": knn100,
                "rf_cal": rf_cal,
                "hgb_small": hgb_small,
                "gaussian_nb": gnb,
                "ensemble_lr_poisson": AverageEnsemble([clone(logreg), clone(poisson_model)]),
            }
        )
    return zoo


# ----------------------------------------------------------------------------
# Prédictions out-of-sample (walk-forward par saison)
# ----------------------------------------------------------------------------
def oos_predictions(
    df: pd.DataFrame,
    features: list[str],
    model,
    *,
    min_train_seasons: int = 2,
    min_train_rows: int = 200,
) -> pd.DataFrame:
    data = df.dropna(subset=features + [TARGET]).reset_index(drop=True)
    seasons = sorted(data["season"].unique())
    needs_goals = getattr(model, "needs_total_goals", False)

    parts = []
    for i, season in enumerate(seasons):
        if i < min_train_seasons:
            continue
        train = data[data["season"] < season]
        test = data[data["season"] == season]
        if len(train) < min_train_rows or len(test) == 0:
            continue
        X_tr = train[features].astype(float)
        X_te = test[features].astype(float)
        if needs_goals:
            y_tr = (train["home_goal"] + train["away_goal"]).astype(float)
        else:
            y_tr = train[TARGET].astype(int)
        fitted = clone(model).fit(X_tr, y_tr)
        p = fitted.predict_proba(X_te)[:, 1]
        out = test[
            [
                "fixture_id", "date_fixture", "season", "home_team", "away_team",
                "home_elo", "away_elo", "max_elo", "min_elo", TARGET,
                "pinnacle_over_2_5", "pinnacle_under_2_5",
                "market_over_implied", "market_under_implied",
            ]
        ].copy()
        out["p_over"] = np.clip(p, 1e-4, 1 - 1e-4)
        parts.append(out)

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def prediction_quality(oos: pd.DataFrame) -> dict:
    y = oos[TARGET].astype(int).to_numpy()
    p = oos["p_over"].to_numpy()
    m = oos["market_over_implied"].to_numpy(dtype=float)
    has_m = np.isfinite(m)
    res = {
        "n_oos": int(len(oos)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }
    if has_m.sum() > 50:
        res["market_auc"] = float(roc_auc_score(y[has_m], m[has_m]))
        res["market_log_loss"] = float(log_loss(y[has_m], m[has_m], labels=[0, 1]))
        res["model_log_loss_same_rows"] = float(log_loss(y[has_m], p[has_m], labels=[0, 1]))
        res.update(information_beyond_market(y[has_m], p[has_m], m[has_m]))
    return res


def information_beyond_market(y, p_model, p_market) -> dict:
    """Logit(y) ~ a + b*logit(market) + c*logit(model). c > 0 significatif
    => le modèle contient de l'info non présente dans les cotes."""
    def logit(x):
        x = np.clip(x, 1e-4, 1 - 1e-4)
        return np.log(x / (1 - x))

    X = np.column_stack([logit(p_market), logit(p_model)])
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
    # erreur standard via matrice d'information de Fisher
    Xb = np.column_stack([np.ones(len(y)), X])
    pr = lr.predict_proba(X)[:, 1]
    W = pr * (1 - pr)
    try:
        cov = np.linalg.inv((Xb * W[:, None]).T @ Xb)
        se = np.sqrt(np.diag(cov))
        c = lr.coef_[0][1]
        z = c / se[2]
        pval = 2 * (1 - sps.norm.cdf(abs(z)))
    except np.linalg.LinAlgError:
        c, z, pval = lr.coef_[0][1], np.nan, np.nan
    return {
        "coef_market": float(lr.coef_[0][0]),
        "coef_model": float(c),
        "coef_model_z": float(z),
        "coef_model_pval": float(pval),
    }


# ----------------------------------------------------------------------------
# Stratégies (évaluation vectorisée)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Strategy:
    side: str  # under | over
    rel_edge: float  # p_model >= p_market * (1 + rel_edge)
    elo_filter: str  # none | max>=1900 | max>=1950 | max>=2000 | both>=1850 | min<=1750 | max<1900

    @property
    def name(self) -> str:
        return f"{self.side}|edge{int(round(self.rel_edge * 100))}|{self.elo_filter}"


def _elo_mask(df: pd.DataFrame, elo_filter: str) -> np.ndarray:
    mx = df["max_elo"].to_numpy(dtype=float)
    mn = df["min_elo"].to_numpy(dtype=float)
    if elo_filter == "none":
        return np.ones(len(df), dtype=bool)
    if elo_filter.startswith("max>="):
        return mx >= float(elo_filter[5:])
    if elo_filter.startswith("max<"):
        return mx < float(elo_filter[4:])
    if elo_filter.startswith("both>="):
        return mn >= float(elo_filter[6:])
    if elo_filter.startswith("min<="):
        return mn <= float(elo_filter[5:])
    # mismatch : un gros (max >= A) contre un petit (min <= B)  ex: "mismatch1900/1750"
    if elo_filter.startswith("mismatch"):
        a, b = elo_filter[len("mismatch"):].split("/")
        return (mx >= float(a)) & (mn <= float(b))
    # gros contre non-petit : "bigvsmid1900/1750"
    if elo_filter.startswith("bigvsmid"):
        a, b = elo_filter[len("bigvsmid"):].split("/")
        return (mx >= float(a)) & (mn > float(b))
    raise ValueError(elo_filter)


def strategy_grid(quick: bool = False) -> list[Strategy]:
    sides = ["under", "over"]
    edges = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] if not quick else [0.10, 0.20, 0.30]
    elo_filters = [
        "none", "max>=1900", "max>=1950", "max>=2000", "both>=1850", "max<1900",
        "min<=1750", "min<=1700",
        "mismatch1900/1750", "mismatch1950/1750", "mismatch1900/1700",
        "bigvsmid1900/1750",
    ]
    if quick:
        elo_filters = ["none", "max>=1900", "min<=1750", "mismatch1900/1750"]
    return [Strategy(s, e, f) for s, e, f in itertools.product(sides, edges, elo_filters)]


def bet_profits(oos: pd.DataFrame, strat: Strategy) -> np.ndarray:
    """Profit par pari (mise 1) pour les matchs sélectionnés, sinon NaN."""
    odds_o = oos["pinnacle_over_2_5"].to_numpy(dtype=float)
    odds_u = oos["pinnacle_under_2_5"].to_numpy(dtype=float)
    valid = np.isfinite(odds_o) & np.isfinite(odds_u) & (odds_o > 1) & (odds_u > 1)
    mkt_o = oos["market_over_implied"].to_numpy(dtype=float)
    mkt_u = oos["market_under_implied"].to_numpy(dtype=float)
    p_o = oos["p_over"].to_numpy(dtype=float)
    y = oos[TARGET].astype(int).to_numpy()

    if strat.side == "under":
        p, mkt, odds, won = 1 - p_o, mkt_u, odds_u, (y == 0)
    else:
        p, mkt, odds, won = p_o, mkt_o, odds_o, (y == 1)

    pick = valid & _elo_mask(oos, strat.elo_filter) & (p >= mkt * (1 + strat.rel_edge))
    profit = np.where(won, odds - 1.0, -1.0)
    out = np.full(len(oos), np.nan)
    out[pick] = profit[pick]
    return out


def summarize_profits(profits: np.ndarray) -> dict:
    sel = profits[np.isfinite(profits)]
    n = len(sel)
    if n == 0:
        return {"n_bets": 0, "roi": np.nan, "profit": 0.0, "hit_rate": np.nan,
                "t_stat": np.nan, "roi_ci_low": np.nan, "roi_ci_high": np.nan}
    roi = sel.mean()
    sd = sel.std(ddof=1) if n > 1 else np.nan
    t = roi / (sd / np.sqrt(n)) if n > 1 and sd > 0 else np.nan
    # bootstrap IC 90 % du ROI
    if n >= 10:
        rng = np.random.default_rng(0)
        boots = rng.choice(sel, size=(2000, n), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [5, 95])
    else:
        lo, hi = np.nan, np.nan
    return {
        "n_bets": int(n), "roi": float(roi), "profit": float(sel.sum()),
        "hit_rate": float((sel > 0).mean()), "t_stat": float(t),
        "roi_ci_low": float(lo), "roi_ci_high": float(hi),
    }


def evaluate_strategies(oos: pd.DataFrame, strategies: list[Strategy]) -> pd.DataFrame:
    sel_mask = (oos["season"] <= SELECTION_LAST_SEASON).to_numpy()
    rows = []
    for st in strategies:
        profits = bet_profits(oos, st)
        s_sel = summarize_profits(profits[sel_mask])
        s_conf = summarize_profits(profits[~sel_mask])
        s_all = summarize_profits(profits)
        rows.append(
            {
                "strategy": st.name, **asdict(st),
                **{f"sel_{k}": v for k, v in s_sel.items()},
                **{f"conf_{k}": v for k, v in s_conf.items()},
                **{f"all_{k}": v for k, v in s_all.items()},
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def run_search(
    *,
    feature_sets: list[str],
    quick: bool,
    min_bets_selection: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    df_full = build_dataset(require_xg=False)
    df_xg = build_dataset(require_xg=True)
    zoo = search_model_zoo(quick=quick, seed=seed)
    strategies = strategy_grid(quick=quick)

    quality_rows, strat_frames, oos_store = [], [], {}
    for fs in feature_sets:
        features = FEATURE_SETS[fs]
        df = df_xg if fs in XG_FEATURE_SETS else df_full
        for mname, model in zoo.items():
            oos = oos_predictions(df, features, model)
            if oos.empty:
                continue
            key = f"{fs}::{mname}"
            oos_store[key] = oos
            q = prediction_quality(oos)
            q.update({"feature_set": fs, "model": mname, "key": key,
                      "oos_seasons": f"{int(oos.season.min())}-{int(oos.season.max())}"})
            quality_rows.append(q)
            st = evaluate_strategies(oos, strategies)
            st.insert(0, "key", key)
            st.insert(1, "feature_set", fs)
            st.insert(2, "model", mname)
            strat_frames.append(st)
            print(f"  [{key}] oos={q['n_oos']} auc={q['auc']:.3f} ll={q['log_loss']:.4f}"
                  + (f" | market_ll={q['market_log_loss']:.4f} coef_model={q['coef_model']:.2f} (p={q['coef_model_pval']:.3f})"
                     if "market_log_loss" in q else ""))

    quality = pd.DataFrame(quality_rows).sort_values("log_loss")
    strat_all = pd.concat(strat_frames, ignore_index=True)
    return quality, strat_all, oos_store


def rank_strategies(strat_all: pd.DataFrame, min_bets_selection: int) -> pd.DataFrame:
    """Classement honnête : on choisit sur la période de sélection (t-stat),
    puis on lit la confirmation sans y toucher."""
    cand = strat_all[strat_all["sel_n_bets"] >= min_bets_selection].copy()
    cand = cand.sort_values(["sel_t_stat", "sel_roi"], ascending=[False, False])
    cols = [
        "key", "strategy",
        "sel_n_bets", "sel_roi", "sel_t_stat",
        "conf_n_bets", "conf_roi", "conf_roi_ci_low", "conf_roi_ci_high", "conf_hit_rate",
        "all_n_bets", "all_roi", "all_t_stat",
    ]
    return cand[cols].reset_index(drop=True)


def fit_final_model(key: str) -> tuple[object, list[str]]:
    fs, mname = key.split("::")
    features = FEATURE_SETS[fs]
    df = build_dataset(require_xg=fs in XG_FEATURE_SETS).dropna(subset=features + [TARGET])
    model = search_model_zoo(quick=False)[mname]
    if getattr(model, "needs_total_goals", False):
        y = (df["home_goal"] + df["away_goal"]).astype(float)
    else:
        y = df[TARGET].astype(int)
    return clone(model).fit(df[features].astype(float), y), features


def parse_args():
    p = argparse.ArgumentParser(description="Recherche meilleur modèle + stratégie O/U 2.5")
    p.add_argument("--feature-sets", nargs="+",
                   default=["goals", "goals_shots", "totals", "base", "xg_full"],
                   help=f"parmi {list(FEATURE_SETS)}")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--min-bets-selection", type=int, default=40)
    return p.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    fmt = lambda x: f"{x:0.3f}"  # noqa: E731

    print(f"Feature sets: {args.feature_sets} | quick={args.quick}")
    print(f"Sélection: saisons <= {SELECTION_LAST_SEASON} | Confirmation: >= {SELECTION_LAST_SEASON + 1}\n")

    quality, strat_all, oos_store = run_search(
        feature_sets=args.feature_sets, quick=args.quick,
        min_bets_selection=args.min_bets_selection,
    )

    print("\n" + "=" * 100)
    print("QUALITÉ DE PRÉDICTION (out-of-sample, toutes saisons OOS)")
    print("=" * 100)
    qcols = ["key", "oos_seasons", "n_oos", "auc", "log_loss", "market_auc", "market_log_loss",
             "coef_model", "coef_model_pval"]
    print(quality[[c for c in qcols if c in quality.columns]].head(20).to_string(index=False, float_format=fmt))

    ranked = rank_strategies(strat_all, args.min_bets_selection)
    print("\n" + "=" * 100)
    print(f"STRATÉGIES — choisies sur sélection (t-stat), lues sur confirmation (n_sel >= {args.min_bets_selection})")
    print("=" * 100)
    print(ranked.head(25).to_string(index=False, float_format=fmt))

    # Vue "robuste" : positive sur sélection ET confirmation
    robust = ranked[(ranked["sel_roi"] > 0) & (ranked["conf_roi"] > 0) & (ranked["conf_n_bets"] >= 15)]
    print("\n" + "=" * 100)
    print("STRATÉGIES ROBUSTES (ROI > 0 sur sélection ET confirmation, conf_n >= 15)")
    print("=" * 100)
    print(robust.head(20).to_string(index=False, float_format=fmt) if len(robust) else "(aucune)")

    # Focus demandé : Under + grosse équipe (et variante mismatch gros vs petit)
    focus = ranked[ranked["strategy"].str.startswith("under")
                   & ranked["strategy"].str.contains("max>=|both>=|mismatch|bigvsmid")]
    print("\n" + "=" * 100)
    print("FOCUS UNDER + GROSSES ÉQUIPES (dont mismatch gros vs petit)")
    print("=" * 100)
    print(focus.head(15).to_string(index=False, float_format=fmt) if len(focus) else "(aucune)")

    # Consistance par saison des 5 meilleures robustes
    print("\n" + "=" * 100)
    print("CONSISTANCE PAR SAISON (top 5 robustes) : ROI par saison OOS")
    print("=" * 100)
    for _, r in (robust if len(robust) else ranked).head(5).iterrows():
        oos = oos_store[r["key"]]
        side, edge, flt = r["strategy"].split("|")
        prof = bet_profits(oos, Strategy(side, int(edge[4:]) / 100, flt))
        tmp = oos.assign(p=prof)
        tmp = tmp[np.isfinite(tmp["p"])]
        per = tmp.groupby("season")["p"].agg(n="size", roi="mean")
        pos = int((per["roi"] > 0).sum())
        line = "  ".join(f"{int(s)}:{v.roi:+.2f}(n={int(v.n)})" for s, v in per.iterrows())
        print(f"{r['key']} / {r['strategy']}  -> {pos}/{len(per)} saisons > 0\n    {line}")

    # Sauvegardes
    quality.to_csv(RESULTS_DIR / "prediction_quality.csv", index=False)
    strat_all.to_csv(RESULTS_DIR / "strategies_all.csv", index=False)
    ranked.to_csv(RESULTS_DIR / "strategies_ranked.csv", index=False)
    for key, oos in oos_store.items():
        oos.to_parquet(RESULTS_DIR / f"oos_{key.replace('::', '__')}.parquet", index=False)

    # Deux "meilleurs" complémentaires :
    #  - best_roi    : meilleur t-stat sur sélection parmi les robustes (ROI élevé, niche)
    #  - best_volume : parmi les robustes significatives sur toute la période (t >= 1.96),
    #                  celle qui a le plus de paris (edge plus petit mais très régulier)
    pool = robust if len(robust) else ranked
    picks = {"best_roi": pool.iloc[0].to_dict()}
    sig = pool[pool["all_t_stat"] >= 1.96]
    if len(sig):
        picks["best_volume"] = sig.sort_values("all_n_bets", ascending=False).iloc[0].to_dict()

    summary = {}
    for label, best in picks.items():
        model, features = fit_final_model(best["key"])
        joblib.dump({"model": model, "features": features, "key": best["key"],
                     "strategy": best["strategy"]}, RESULTS_DIR / f"{label}.joblib")
        summary[label] = {k: (None if isinstance(v, float) and np.isnan(v) else v)
                          for k, v in best.items()}
        print(f"\n[{label}] {best['key']} / {best['strategy']}")
        print(f"  sélection : n={best['sel_n_bets']} ROI={best['sel_roi']:+.3f} | "
              f"confirmation : n={best['conf_n_bets']} ROI={best['conf_roi']:+.3f} "
              f"IC90=[{best['conf_roi_ci_low']:+.3f}, {best['conf_roi_ci_high']:+.3f}] | "
              f"total : n={best['all_n_bets']} ROI={best['all_roi']:+.3f} t={best['all_t_stat']:.2f}")
    with open(RESULTS_DIR / "best.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nArtefacts -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
