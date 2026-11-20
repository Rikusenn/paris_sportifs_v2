#!/usr/bin/env python3
"""Tests d'overfit / tests multiples sur la grille de stratégies.

Trois questions distinctes :
1. Bonferroni / FDR : parmi les t-stats observés, lesquels survivent
   à une correction du nombre de stratégies testées (un modèle fixé) ?
2. Reality Check (White 2000, version simulée) : si les cotes sont JUSTES
   (chaque match Over avec p = p_marché), à quelle fréquence une recherche
   sur la même grille produit un t-stat / ROI au moins aussi fort que le nôtre ?
3. Permutation des proba modèle : si on mélange p_modèle (l'ELO et les cotes
   restent), la stratégie Under+petits survit-elle ? (le signal vient-il du
   modèle ou seulement du filtre ELO ?)

Usage :
    python -m ml_tests.overfit_check
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml_tests.search_best import (
        SELECTION_LAST_SEASON,
        TARGET,
        Strategy,
        bet_profits,
        strategy_grid,
        summarize_profits,
    )
else:
    from .search_best import (
        SELECTION_LAST_SEASON,
        TARGET,
        Strategy,
        bet_profits,
        strategy_grid,
        summarize_profits,
    )

RESULTS = Path(__file__).resolve().parent / "results" / "search"
KEY_REC = "goals_shots::logreg"
STRAT_REC = Strategy("under", 0.10, "min<=1750")
MIN_BETS_SEL = 40
N_PERM_MODEL = 800
N_PERM_ALL = 250
SEED = 0


def _t_stat(pnl: np.ndarray) -> float:
    n = pnl.size
    if n < 2:
        return np.nan
    sd = pnl.std(ddof=1)
    if sd <= 0:
        return np.nan
    return float(pnl.mean() / (sd / np.sqrt(n)))


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def _prepare_picks(oos: pd.DataFrame, strategies: list[Strategy]) -> list[dict]:
    """Pré-calcule masques / cotes (indépendants du résultat du match)."""
    sel = (oos["season"] <= SELECTION_LAST_SEASON).to_numpy()
    conf = ~sel
    packs = []
    for st in strategies:
        pnl = bet_profits(oos, st)  # NaN si pas pick ; sert à récupérer le masque
        pick = np.isfinite(pnl)
        # Recalcule les cotes du côté joué
        if st.side == "under":
            odds = oos["pinnacle_under_2_5"].to_numpy(dtype=float)
            side_over = False
        else:
            odds = oos["pinnacle_over_2_5"].to_numpy(dtype=float)
            side_over = True
        packs.append(
            {
                "name": st.name,
                "pick": pick,
                "sel": pick & sel,
                "conf": pick & conf,
                "odds": odds,
                "side_over": side_over,
            }
        )
    return packs


def _stats_from_y(packs: list[dict], y_over: np.ndarray, min_bets: int) -> dict:
    """y_over True = le match finit Over. Retourne max t-stat sélection + ROI
    de la stratégie choisie (meilleur t-stat sel, n>=min_bets) sur conf et all."""
    best_t, best_i = -np.inf, None
    ts_all = []
    for i, pk in enumerate(packs):
        idx = pk["sel"]
        n = int(idx.sum())
        if n < min_bets:
            ts_all.append(np.nan)
            continue
        won = y_over[idx] if pk["side_over"] else ~y_over[idx]
        pnl = np.where(won, pk["odds"][idx] - 1.0, -1.0)
        t = _t_stat(pnl)
        ts_all.append(t)
        if np.isfinite(t) and t > best_t:
            best_t, best_i = t, i
    if best_i is None:
        return {"max_sel_t": np.nan, "chosen": None, "conf_roi": np.nan, "all_roi": np.nan, "sel_roi": np.nan}

    def roi_of(mask):
        if mask.sum() == 0:
            return np.nan
        won = y_over[mask] if packs[best_i]["side_over"] else ~y_over[mask]
        pnl = np.where(won, packs[best_i]["odds"][mask] - 1.0, -1.0)
        return float(pnl.mean())

    pk = packs[best_i]
    return {
        "max_sel_t": float(best_t),
        "chosen": pk["name"],
        "sel_roi": roi_of(pk["sel"]),
        "conf_roi": roi_of(pk["conf"]),
        "all_roi": roi_of(pk["pick"]),
        "n_valid_strats": int(np.isfinite(ts_all).sum()),
    }


def reality_check(oos: pd.DataFrame, strategies: list[Strategy], n_perm: int, seed: int) -> pd.DataFrame:
    """Sous H0 : Over ~ Bernoulli(p_marché), cotes justes (à la vig près)."""
    packs = _prepare_picks(oos, strategies)
    p_mkt = np.clip(oos["market_over_implied"].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_perm):
        y = rng.random(len(oos)) < p_mkt
        rows.append(_stats_from_y(packs, y, MIN_BETS_SEL))
    return pd.DataFrame(rows)


def shuffle_p_model(oos: pd.DataFrame, strat: Strategy, n_perm: int, seed: int) -> np.ndarray:
    """Mélange p_over (le modèle n'a plus de lien avec le match), garde y/cotes/ELO."""
    rng = np.random.default_rng(seed)
    p = oos["p_over"].to_numpy().copy()
    rois = np.empty(n_perm)
    tmp = oos.copy()
    for i in range(n_perm):
        tmp["p_over"] = rng.permutation(p)
        pnl = bet_profits(tmp, strat)
        sel = pnl[np.isfinite(pnl)]
        rois[i] = sel.mean() if len(sel) else np.nan
    return rois


def observed_choice(oos: pd.DataFrame, strategies: list[Strategy]) -> dict:
    packs = _prepare_picks(oos, strategies)
    y = oos[TARGET].astype(int).to_numpy() == 1
    out = _stats_from_y(packs, y, MIN_BETS_SEL)
    # stats de la stratégie recommandée, même si ce n'est pas le max t
    rec = bet_profits(oos, STRAT_REC)
    sel_m = (oos["season"] <= SELECTION_LAST_SEASON).to_numpy()
    out["rec"] = {
        "sel": summarize_profits(rec[sel_m]),
        "conf": summarize_profits(rec[~sel_m]),
        "all": summarize_profits(rec),
    }
    return out


def fdr_table(oos: pd.DataFrame, strategies: list[Strategy]) -> pd.DataFrame:
    sel_m = (oos["season"] <= SELECTION_LAST_SEASON).to_numpy()
    rows = []
    for st in strategies:
        pnl = bet_profits(oos, st)
        s = summarize_profits(pnl[sel_m])
        if s["n_bets"] < MIN_BETS_SEL or not np.isfinite(s["t_stat"]):
            continue
        # p-value bilatérale du t de Student
        pval = 2 * (1 - sps.t.cdf(abs(s["t_stat"]), df=s["n_bets"] - 1))
        rows.append(
            {
                "strategy": st.name,
                "sel_n": s["n_bets"],
                "sel_roi": s["roi"],
                "sel_t": s["t_stat"],
                "p_raw": pval,
                "all_roi": summarize_profits(pnl)["roi"],
                "all_t": summarize_profits(pnl)["t_stat"],
            }
        )
    tab = pd.DataFrame(rows)
    if tab.empty:
        return tab
    n = len(tab)
    tab["p_bonferroni"] = np.clip(tab["p_raw"] * n, 0, 1)
    tab["q_bh"] = _bh_fdr(tab["p_raw"].to_numpy())
    return tab.sort_values("p_raw")


def p_ge(obs: float, null: np.ndarray) -> float:
    x = null[np.isfinite(null)]
    if len(x) == 0 or not np.isfinite(obs):
        return np.nan
    return float((np.sum(x >= obs) + 1) / (len(x) + 1))


def main():
    oos_path = RESULTS / f"oos_{KEY_REC.replace('::', '__')}.parquet"
    oos = pd.read_parquet(oos_path)
    oos[TARGET] = oos[TARGET].astype(int)
    strategies = strategy_grid(quick=False)
    print(f"Modèle fixé : {KEY_REC}")
    print(f"Grille : {len(strategies)} stratégies | min_bets_sel={MIN_BETS_SEL}")
    print(f"Matchs OOS : {len(oos)}  saisons {int(oos.season.min())}-{int(oos.season.max())}\n")

    obs = observed_choice(oos, strategies)
    rec = obs["rec"]
    print("=" * 90)
    print("OBSERVÉ")
    print("=" * 90)
    print(f"Meilleure stratégie *sur la sélection* (t-stat, n≥{MIN_BETS_SEL}) : {obs['chosen']}")
    print(f"  sel t={obs['max_sel_t']:.3f}  sel ROI={obs['sel_roi']:+.3f}  "
          f"conf ROI={obs['conf_roi']:+.3f}  all ROI={obs['all_roi']:+.3f}")
    print(f"Stratégie recommandée {STRAT_REC.name} :")
    print(f"  sel n={rec['sel']['n_bets']} ROI={rec['sel']['roi']:+.3f} t={rec['sel']['t_stat']:.3f}")
    print(f"  conf n={rec['conf']['n_bets']} ROI={rec['conf']['roi']:+.3f} t={rec['conf']['t_stat']:.3f}")
    print(f"  all  n={rec['all']['n_bets']} ROI={rec['all']['roi']:+.3f} t={rec['all']['t_stat']:.3f}")

    # --- 1. Bonferroni / BH ---
    print("\n" + "=" * 90)
    print(f"1) CORRECTION TESTS MULTIPLES (grille du SEUL modèle {KEY_REC}, sélection)")
    print("=" * 90)
    fdr = fdr_table(oos, strategies)
    n_tests = len(fdr)
    n_raw = int((fdr.p_raw < 0.05).sum())
    n_bonf = int((fdr.p_bonferroni < 0.05).sum())
    n_bh = int((fdr.q_bh < 0.10).sum())
    print(f"Stratégies testées avec n_sel≥{MIN_BETS_SEL} : {n_tests}")
    print(f"  p brut < 0.05     : {n_raw}")
    print(f"  Bonferroni p < 0.05 : {n_bonf}  (seuil corrigé 0.05/{n_tests} = {0.05/n_tests:.4f})")
    print(f"  BH FDR q < 0.10     : {n_bh}")
    rec_row = fdr[fdr.strategy == STRAT_REC.name]
    if len(rec_row):
        r = rec_row.iloc[0]
        print(f"  → {STRAT_REC.name}: p_brut={r.p_raw:.4f}  p_Bonferroni={r.p_bonferroni:.4f}  q_BH={r.q_bh:.4f}")
    print("\nTop 8 par p brut :")
    print(
        fdr.head(8)[["strategy", "sel_n", "sel_roi", "sel_t", "p_raw", "p_bonferroni", "q_bh"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    # --- 2. Reality Check ---
    print("\n" + "=" * 90)
    print(f"2) REALITY CHECK — H0 : cotes justes (Over ~ p_marché), {N_PERM_MODEL} simulations")
    print("    On rejoue TOUTE la grille et on garde le max t-stat de sélection.")
    print("=" * 90)
    rc = reality_check(oos, strategies, N_PERM_MODEL, SEED)
    p_max_t = p_ge(obs["max_sel_t"], rc["max_sel_t"].to_numpy())
    p_rec_t = p_ge(rec["sel"]["t_stat"], rc["max_sel_t"].to_numpy())
    # conf ROI of the *data-mined* winner vs null winners' conf ROI
    p_conf_mined = p_ge(obs["conf_roi"], rc["conf_roi"].to_numpy())
    p_rec_all = p_ge(rec["all"]["roi"], rc["all_roi"].to_numpy())
    print(f"  max t-stat sélection  observé={obs['max_sel_t']:.3f}  "
          f"null médiane={rc.max_sel_t.median():.3f}  "
          f"null 95%={rc.max_sel_t.quantile(0.95):.3f}  p={p_max_t:.3f}")
    print(f"  t-stat de la reco vs max_t du null : p={p_rec_t:.3f} "
          f"(la reco n'est PAS le max, donc p plus conservateur si on la compare au max)")
    print(f"  ROI confirmation du *gagnant miné* : observé={obs['conf_roi']:+.3f}  "
          f"null médiane={rc.conf_roi.median():+.3f}  p={p_conf_mined:.3f}")
    print(f"  ROI total de la reco vs ROI total des gagnants minés sous H0 : p={p_rec_all:.3f}")

    # --- 3. Shuffle p_model ---
    print("\n" + "=" * 90)
    print(f"3) PERMUTATION p_modèle — H0 : le modèle n'apporte rien (on mélange ses proba)")
    print(f"    Stratégie figée : {STRAT_REC.name}  |  {N_PERM_MODEL} permutations")
    print("=" * 90)
    null_roi = shuffle_p_model(oos, STRAT_REC, N_PERM_MODEL, SEED)
    p_shuf = p_ge(rec["all"]["roi"], null_roi)
    print(f"  ROI observé={rec['all']['roi']:+.3f}  "
          f"null médiane={np.nanmedian(null_roi):+.3f}  "
          f"null 95%={np.nanquantile(null_roi, 0.95):+.3f}  p={p_shuf:.3f}")

    # --- 4. Tous les modèles : max-t ---
    print("\n" + "=" * 90)
    print(f"4) REALITY CHECK MULTI-MODÈLES ({N_PERM_ALL} simus)")
    print("    On prend le max t-stat de sélection sur TOUS les fichiers OOS × grille.")
    print("=" * 90)
    parquets = sorted(RESULTS.glob("oos_*.parquet"))
    # Uniquement goals / goals_shots / totals (même historique, comparable)
    parquets = [p for p in parquets if any(x in p.name for x in ("goals__", "goals_shots__", "totals__"))]
    all_oos = []
    for p in parquets:
        d = pd.read_parquet(p)
        d[TARGET] = d[TARGET].astype(int)
        all_oos.append((p.stem, d, _prepare_picks(d, strategies)))

    # observé max t across models
    y_obs_t = []
    for name, d, packs in all_oos:
        y = d[TARGET].to_numpy() == 1
        y_obs_t.append(_stats_from_y(packs, y, MIN_BETS_SEL)["max_sel_t"])
    obs_max_all = float(np.nanmax(y_obs_t))
    print(f"  {len(all_oos)} modèles-feature sets | max t-stat observé (sélection) = {obs_max_all:.3f}")

    rng = np.random.default_rng(SEED + 1)
    # Même tirage de résultats pour tous les modèles (mêmes fixture_id).
    ref = all_oos[0][1]
    p_mkt_ref = np.clip(ref["market_over_implied"].to_numpy(dtype=float), 1e-4, 1 - 1e-4)
    fid_ref = ref["fixture_id"].to_numpy()
    n_aligned = sum(1 for _, d, _ in all_oos if set(d["fixture_id"]) == set(fid_ref))
    print(f"  modèles sur le même calendrier : {n_aligned}/{len(all_oos)}")
    fid_to_pos = {int(f): i for i, f in enumerate(fid_ref)}
    null_max = np.empty(N_PERM_ALL)
    for i in range(N_PERM_ALL):
        y_ref = rng.random(len(ref)) < p_mkt_ref
        mx = -np.inf
        for _, d, packs in all_oos:
            idx = d["fixture_id"].map(fid_to_pos)
            if idx.isna().any():
                continue
            y_d = y_ref[idx.to_numpy(dtype=int)]
            t = _stats_from_y(packs, y_d, MIN_BETS_SEL)["max_sel_t"]
            if np.isfinite(t) and t > mx:
                mx = t
        null_max[i] = mx
        if (i + 1) % 50 == 0:
            print(f"    ... {i+1}/{N_PERM_ALL}")
    p_all = p_ge(obs_max_all, null_max)
    p_rec_vs_all = p_ge(rec["sel"]["t_stat"], null_max)
    print(f"  null médiane du MAX t={np.median(null_max):.3f}  95%={np.quantile(null_max, 0.95):.3f}")
    print(f"  p(max observé) = {p_all:.3f}")
    print(f"  p(t-stat reco vs ce max-null) = {p_rec_vs_all:.3f}")

    summary = {
        "n_strategies_grid": len(strategies),
        "n_tests_one_model": n_tests,
        "n_raw_sig": n_raw,
        "n_bonferroni_sig": n_bonf,
        "n_bh_q10": n_bh,
        "rec_p_raw": float(rec_row.iloc[0].p_raw) if len(rec_row) else None,
        "rec_p_bonferroni": float(rec_row.iloc[0].p_bonferroni) if len(rec_row) else None,
        "rec_q_bh": float(rec_row.iloc[0].q_bh) if len(rec_row) else None,
        "p_reality_max_t_one_model": p_max_t,
        "p_mined_winner_conf_roi": p_conf_mined,
        "p_shuffle_p_model": p_shuf,
        "p_reality_max_t_all_models": p_all,
        "p_rec_t_vs_all_models_null": p_rec_vs_all,
        "obs_max_sel_t_one_model": obs["max_sel_t"],
        "obs_rec_t_sel": rec["sel"]["t_stat"],
        "obs_rec_roi_all": rec["all"]["roi"],
        "n_models_in_maxt": len(all_oos),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    fdr.to_csv(RESULTS / "overfit_fdr.csv", index=False)
    rc.to_csv(RESULTS / "overfit_reality_check_one_model.csv", index=False)
    with open(RESULTS / "overfit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print("VERDICT")
    print("=" * 90)
    print(json.dumps(summary, indent=2))
    print(f"\nArtefacts -> {RESULTS}/overfit_*.json/csv")


if __name__ == "__main__":
    main()
