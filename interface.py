import os
import time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

load_dotenv()

st.set_page_config(
    page_title="Over 2.5 Scanner",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

BUCKET_NAME = "s3://api-football-710945770560-eu-west-3-an"
FILE_PREDICTION_UPCOMMING_MATCHS = f"{BUCKET_NAME}/gold/prediction_upcomming_matchs.parquet"

# Info PostgreSQL Supabase
HOST = "aws-1-eu-west-1.pooler.supabase.com"
PORT = 5432
DATABASE = "postgres"
USER = "postgres.giqxmlxliyohzheapyof"
PASSWORD = os.getenv("SUPABASE_POSTGRE_PASSWORD")

LEAGUES = {
    39: "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League",
    61: "🇫🇷 Ligue 1",
    78: "🇩🇪 Bundesliga",
    135: "🇮🇹 Serie A",
    140: "🇪🇸 La Liga",
}

RESULT_OPTIONS = ["⏳ En attente", "✅ Oui", "❌ Non"]
INITIAL_BANKROLL = 50.0
KELLY_FRACTION = 0.10
MAX_STAKE_PCT = 0.03

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 12px;
        padding: 14px 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine():
    url = URL.create(
        drivername="postgresql+psycopg2",
        username=USER,
        password=PASSWORD,
        host=HOST,
        port=PORT,
        database=DATABASE,
    )
    engine = create_engine(url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS mes_paris (
                    fixture_id   BIGINT PRIMARY KEY,
                    date_fixture TIMESTAMPTZ,
                    championnat  TEXT,
                    home_team    TEXT,
                    away_team    TEXT,
                    proba_over25 DOUBLE PRECISION,
                    cote_model25 DOUBLE PRECISION,
                    cote_jouee   DOUBLE PRECISION NOT NULL,
                    mise         DOUBLE PRECISION NOT NULL,
                    bookmaker    TEXT,
                    is_win       BOOLEAN,
                    gain_perte   DOUBLE PRECISION,
                    date_pari    TIMESTAMPTZ DEFAULT NOW()
                );
                ALTER TABLE mes_paris ADD COLUMN IF NOT EXISTS is_win BOOLEAN;
                ALTER TABLE mes_paris ADD COLUMN IF NOT EXISTS gain_perte DOUBLE PRECISION;
                """
            )
        )
    return engine


@st.cache_data(ttl=300)
def load_predictions() -> pd.DataFrame:
    df = pd.read_parquet(FILE_PREDICTION_UPCOMMING_MATCHS, engine="pyarrow")
    df["date_fixture"] = pd.to_datetime(df["date_fixture"], utc=True).dt.tz_convert("Europe/Paris")
    if "id_championnat" in df.columns:
        df["championnat"] = df["id_championnat"].map(LEAGUES).fillna(df["id_championnat"].astype(str))
    else:
        df["championnat"] = "—"
    return df.sort_values("date_fixture").reset_index(drop=True)


def _fetch_one_pinnacle_odd(fixture_id: int, api_key: str):
    for attempt in range(3):
        try:
            r = requests.get(
                "https://v3.football.api-sports.io/odds",
                headers={"x-apisports-key": api_key},
                params={"fixture": int(fixture_id), "bet": 5, "bookmaker": 4},  # 4 = Pinnacle, 5 = Goals O/U
                timeout=10,
            )
            if not r.ok:
                time.sleep(0.6 * (attempt + 1))
                continue
            payload = r.json()
            if payload.get("errors"):
                # API-Football renvoie HTTP 200 avec errors={"rateLimit": ...} si trop rapide
                time.sleep(1.0 * (attempt + 1))
                continue
            resp = payload.get("response", [])
            if not resp:
                return fixture_id, None
            for bk in resp[0].get("bookmakers", []):
                for b in bk.get("bets", []):
                    for v in b.get("values", []):
                        if v.get("value") == "Over 2.5":
                            return fixture_id, float(v["odd"])
            return fixture_id, None
        except Exception:
            time.sleep(0.5)
    return fixture_id, None


@st.cache_data(ttl=900)
def fetch_pinnacle_odds(fixture_ids: tuple[int, ...]) -> dict[int, float | None]:
    api_key = os.getenv("API_FOOT_KEY")
    if not api_key or not fixture_ids:
        return {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda fid: _fetch_one_pinnacle_odd(fid, api_key), fixture_ids))
    return dict(results)


def load_bets(engine) -> pd.DataFrame:
    with engine.connect() as conn:
        bets = pd.read_sql(text("SELECT * FROM mes_paris ORDER BY date_fixture DESC"), conn)
    if len(bets) > 0:
        bets["date_fixture"] = pd.to_datetime(bets["date_fixture"], utc=True).dt.tz_convert("Europe/Paris")
        bets["date_pari"] = pd.to_datetime(bets["date_pari"], utc=True).dt.tz_convert("Europe/Paris")
    return bets


def upsert_bet(engine, row: pd.Series, cote_jouee: float, mise: float, bookmaker: str):
    sql = text(
        """
        INSERT INTO mes_paris (
            fixture_id, date_fixture, championnat, home_team, away_team,
            proba_over25, cote_model25, cote_jouee, mise, bookmaker, is_win, gain_perte, date_pari
        )
        VALUES (
            :fixture_id, :date_fixture, :championnat, :home_team, :away_team,
            :proba_over25, :cote_model25, :cote_jouee, :mise, :bookmaker, NULL, NULL, NOW()
        )
        ON CONFLICT (fixture_id) DO UPDATE SET
            cote_jouee = EXCLUDED.cote_jouee,
            mise       = EXCLUDED.mise,
            bookmaker  = EXCLUDED.bookmaker,
            gain_perte = CASE
                WHEN mes_paris.is_win IS TRUE  THEN ROUND((EXCLUDED.mise * (EXCLUDED.cote_jouee - 1))::numeric, 2)::double precision
                WHEN mes_paris.is_win IS FALSE THEN ROUND((-EXCLUDED.mise)::numeric, 2)::double precision
                ELSE NULL
            END,
            date_pari  = NOW();
        """
    )
    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "fixture_id": int(row["fixture_id"]),
                "date_fixture": row["date_fixture"].to_pydatetime(),
                "championnat": str(row["championnat"]),
                "home_team": str(row["home_team"]),
                "away_team": str(row["away_team"]),
                "proba_over25": float(row["proba_over25"]),
                "cote_model25": float(row["cote_model25"]),
                "cote_jouee": float(cote_jouee),
                "mise": float(mise),
                "bookmaker": bookmaker,
            },
        )


def update_bet_results(engine, updates: list[dict]):
    sql = text(
        """
        UPDATE mes_paris
        SET is_win = :is_win,
            gain_perte = :gain_perte
        WHERE fixture_id = :fixture_id;
        """
    )
    with engine.begin() as conn:
        for u in updates:
            conn.execute(sql, u)


def delete_bet(engine, fixture_id: int):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM mes_paris WHERE fixture_id = :fid"), {"fid": int(fixture_id)})


def is_win_to_label(val) -> str:
    if pd.isna(val):
        return "⏳ En attente"
    return "✅ Oui" if bool(val) else "❌ Non"


def label_to_is_win(label: str):
    if label == "✅ Oui":
        return True
    if label == "❌ Non":
        return False
    return None


# --- Connexion DB & calcul Bankroll ---
try:
    engine = get_engine()
    bets_df = load_bets(engine)
    db_ok = True
except Exception as e:
    db_ok = False
    bets_df = pd.DataFrame()
    st.error(f"Connexion Supabase impossible : {e}")

settled_pnl = float(bets_df["gain_perte"].dropna().sum()) if len(bets_df) > 0 and "gain_perte" in bets_df.columns else 0.0
current_bankroll = round(INITIAL_BANKROLL + settled_pnl, 2)

# --- Sidebar ---
with st.sidebar:
    st.header("💰 Ma Bankroll")
    st.metric(
        "Bankroll actuelle",
        f"{current_bankroll:.2f} €",
        delta=f"{settled_pnl:+.2f} €" if settled_pnl != 0 else "Départ 50.00 €",
    )
    st.divider()
    st.header("⚙️ Filtres")
    if st.button("🔄 Rafraîchir depuis S3", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    df_raw = load_predictions()

    ligues_dispo = sorted(df_raw["championnat"].unique())
    ligues_sel = st.multiselect("Championnats", options=ligues_dispo, default=ligues_dispo)
    search_team = st.text_input("Rechercher une équipe", placeholder="ex: Arsenal, PSG...")

    st.divider()
    st.caption("Stratégie : Over 2.5 | Cote modèle 1.30–2.00 | Edge +5% à +15%")

# --- Filtrage ---
df = df_raw[df_raw["championnat"].isin(ligues_sel)].copy()
if search_team.strip():
    q = search_team.strip().lower()
    df = df[
        df["home_team"].str.lower().str.contains(q, na=False)
        | df["away_team"].str.lower().str.contains(q, na=False)
    ]
df = df.reset_index(drop=True)

# --- Header ---
st.title("⚽ Over 2.5 — Matchs à venir & Suivi des paris")
st.caption("Pipeline Dagster · dbt · DuckDB · Logistic Regression · Supabase PostgreSQL")

tab_upcoming, tab_bets = st.tabs(["📅 Matchs à venir & Saisie", f"🧾 Mes paris ({len(bets_df)})"])

# =====================================================================
# ONGLET 1 : MATCHS À VENIR + FORMULAIRE DE SAISIE
# =====================================================================
with tab_upcoming:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matchs à surveiller", len(df))
    if len(df) > 0:
        c2.metric("Proba Over moyenne", f"{df['proba_over25'].mean() * 100:.1f} %")
        c3.metric("Cote modèle moyenne", f"{df['cote_model25'].mean():.2f}")
        c4.metric("Prochain coup d'envoi", df["date_fixture"].iloc[0].strftime("%d/%m à %H:%M"))
    else:
        c2.metric("Proba Over moyenne", "—")
        c3.metric("Cote modèle moyenne", "—")
        c4.metric("Prochain coup d'envoi", "—")

    st.write("")

    if len(df) == 0:
        st.info("Aucun match ne correspond aux filtres sélectionnés.")
    else:
        bets_map = (
            {int(r["fixture_id"]): f"✅ Joué @{r['cote_jouee']:.2f} ({r['mise']:.1f}€)" for _, r in bets_df.iterrows()}
            if len(bets_df) > 0
            else {}
        )

        pinnacle_odds = fetch_pinnacle_odds(tuple(int(x) for x in df["fixture_id"].tolist()))
        df["cote_pinnacle"] = df["fixture_id"].map(lambda fid: pinnacle_odds.get(int(fid)))

        def get_signal(r) -> str:
            c = r["cote_pinnacle"]
            if pd.isna(c):
                return "—"
            if float(r["cote_min25"]) <= c <= float(r["cote_max25"]):
                return "🔥 VALUE BET"
            if c > float(r["cote_max25"]):
                return "⚠️ Edge >15%"
            return "❌ Trop basse"

        df_table = pd.DataFrame(
            {
                "Statut": [bets_map.get(int(fid), "⏳ À voir") for fid in df["fixture_id"]],
                "Signal": [get_signal(r) for _, r in df.iterrows()],
                "Date": df["date_fixture"].dt.strftime("%d/%m · %H:%M"),
                "Championnat": df["championnat"],
                "Domicile": df["home_team"],
                "Extérieur": df["away_team"],
                "Proba Over 2.5": df["proba_over25"] * 100,
                "Cote Modèle": df["cote_model25"],
                "Fourchette (5-15%)": df.apply(lambda r: f"{r['cote_min25']:.2f} – {r['cote_max25']:.2f}", axis=1),
                "Cote Pinnacle": df["cote_pinnacle"],
                "Elo Dom": df["home_elo"],
                "Elo Ext": df["away_elo"],
            }
        )

        st.dataframe(
            df_table,
            use_container_width=True,
            hide_index=True,
            height=min(520, 42 + 35 * len(df_table)),
            column_config={
                "Proba Over 2.5": st.column_config.ProgressColumn(
                    "Proba Over 2.5", format="%.1f %%", min_value=0, max_value=100
                ),
                "Cote Modèle": st.column_config.NumberColumn("Cote Modèle", format="%.2f"),
                "Cote Pinnacle": st.column_config.NumberColumn("Cote Pinnacle", format="%.2f"),
                "Elo Dom": st.column_config.NumberColumn("Elo Dom", format="%.0f"),
                "Elo Ext": st.column_config.NumberColumn("Elo Ext", format="%.0f"),
            },
        )

        # --- Formulaire d'enregistrement d'un pari ---
        if db_ok:
            st.divider()
            st.subheader("📝 Enregistrer un pari joué")

            labels = [
                f"{r['date_fixture'].strftime('%d/%m %H:%M')} · {r['championnat']} — {r['home_team']} vs {r['away_team']} (cible {r['cote_min25']:.2f}–{r['cote_max25']:.2f})"
                for _, r in df.iterrows()
            ]
            idx_sel = st.selectbox("Sélectionne un match", range(len(df)), format_func=lambda i: labels[i])
            match_sel = df.iloc[idx_sel]
            fid_sel = int(match_sel["fixture_id"])

            existing = bets_df[bets_df["fixture_id"] == fid_sel] if len(bets_df) > 0 else pd.DataFrame()
            pin_val = match_sel["cote_pinnacle"]
            if len(existing) > 0:
                default_cote = float(existing["cote_jouee"].iloc[0])
            elif pd.notna(pin_val):
                default_cote = round(float(pin_val), 2)
            else:
                default_cote = round(float(match_sel["cote_min25"]), 2)
            bookmakers = ["Winamax", "Unibet", "Betclic", "Parions Sport", "Pinnacle (Paper)", "Polymarket (Paper)", "Autre"]
            default_bk_idx = (
                bookmakers.index(existing["bookmaker"].iloc[0])
                if len(existing) > 0 and existing["bookmaker"].iloc[0] in bookmakers
                else 0
            )

            # Calcul en direct de l'edge et de la mise conseillée (1/10 Kelly, cap 3%)
            f1, f2, f3 = st.columns(3)
            cote_jouee = f1.number_input("Cote réelle vue sur le marché", min_value=1.01, value=default_cote, step=0.01, format="%.2f", key=f"cote_{fid_sel}")
            edge_reel = float(match_sel["proba_over25"]) * cote_jouee - 1.0
            in_range = float(match_sel["cote_min25"]) <= cote_jouee <= float(match_sel["cote_max25"])
            mise_conseillee = (
                round(current_bankroll * min(max(KELLY_FRACTION * edge_reel / (cote_jouee - 1.0), 0.0), MAX_STAKE_PCT), 2)
                if in_range and current_bankroll > 0
                else 0.0
            )
            default_mise = float(existing["mise"].iloc[0]) if len(existing) > 0 else max(mise_conseillee, 0.50)

            mise = f2.number_input("Mise (€)", min_value=0.10, value=default_mise, step=0.25, format="%.2f", key=f"mise_{fid_sel}")
            bookmaker = f3.selectbox("Plateforme", bookmakers, index=default_bk_idx, key=f"bk_{fid_sel}")

            if in_range:
                st.success(
                    f"✅ **Dans la fourchette [{match_sel['cote_min25']:.2f} – {match_sel['cote_max25']:.2f}]** "
                    f"| Edge : **+{edge_reel * 100:.1f}%** | Mise conseillée (1/10 Kelly sur {current_bankroll:.2f}€) : **{mise_conseillee:.2f} €**"
                )
            elif cote_jouee > float(match_sel["cote_max25"]):
                st.warning(
                    f"⚠️ **Au-dessus de la cote max ({match_sel['cote_max25']:.2f})** "
                    f"| Edge : +{edge_reel * 100:.1f}% — vérifie les blessures/compos avant de jouer."
                )
            else:
                st.error(
                    f"❌ **Sous la cote min ({match_sel['cote_min25']:.2f})** "
                    f"| Edge : {edge_reel * 100:+.1f}% — ne pas jouer."
                )

            if st.button("💾 Enregistrer dans Supabase", type="primary"):
                upsert_bet(engine, match_sel, cote_jouee, mise, bookmaker)
                st.success(f"Pari enregistré : {match_sel['home_team']} vs {match_sel['away_team']} @{cote_jouee:.2f} ({mise:.2f}€)")
                st.rerun()

# =====================================================================
# ONGLET 2 : HISTORIQUE DES PARIS & SAISIE DES RÉSULTATS (is_win / gain_perte)
# =====================================================================
with tab_bets:
    if not db_ok:
        st.warning("Base Supabase non connectée.")
    elif len(bets_df) == 0:
        st.info("Aucun pari enregistré pour l'instant. Utilise le formulaire dans le premier onglet !")
    else:
        settled = bets_df[bets_df["is_win"].notna()]
        total_pnl = float(settled["gain_perte"].sum()) if len(settled) > 0 else 0.0
        total_staked_settled = float(settled["mise"].sum()) if len(settled) > 0 else 0.0
        roi_pct = (total_pnl / total_staked_settled * 100.0) if total_staked_settled > 0 else 0.0
        winrate = (settled["is_win"].astype(bool).mean() * 100.0) if len(settled) > 0 else 0.0

        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Paris joués", f"{len(bets_df)}")
        b2.metric("Total misé", f"{bets_df['mise'].sum():.2f} €")
        b3.metric("Gain / Perte net", f"{total_pnl:+.2f} €")
        b4.metric("ROI réel", f"{roi_pct:+.1f} %" if len(settled) > 0 else "—")
        b5.metric("Winrate", f"{winrate:.1f} %" if len(settled) > 0 else "—")

        st.write("")
        st.caption("Modifie **is_win** (**✅ Oui** / **❌ Non**) ou coche **🗑️** sur les lignes à supprimer, puis clique sur **Enregistrer**.")

        bets_edit = pd.DataFrame(
            {
                "fixture_id": bets_df["fixture_id"].astype(int),
                "Date Match": bets_df["date_fixture"].dt.strftime("%d/%m/%Y %H:%M"),
                "Championnat": bets_df["championnat"],
                "Domicile": bets_df["home_team"],
                "Extérieur": bets_df["away_team"],
                "Cote Modèle": bets_df["cote_model25"],
                "Cote Jouée": bets_df["cote_jouee"],
                "Mise (€)": bets_df["mise"],
                "Plateforme": bets_df["bookmaker"],
                "is_win": [is_win_to_label(v) for v in bets_df["is_win"]],
                "Gain / Perte (€)": bets_df["gain_perte"],
                "Supprimer": False,
            }
        )

        edited = st.data_editor(
            bets_edit,
            use_container_width=True,
            hide_index=True,
            disabled=[
                "fixture_id", "Date Match", "Championnat", "Domicile", "Extérieur",
                "Cote Modèle", "Cote Jouée", "Mise (€)", "Plateforme", "Gain / Perte (€)",
            ],
            column_config={
                "fixture_id": None,
                "Cote Modèle": st.column_config.NumberColumn(format="%.2f"),
                "Cote Jouée": st.column_config.NumberColumn(format="%.2f"),
                "Mise (€)": st.column_config.NumberColumn(format="%.2f €"),
                "is_win": st.column_config.SelectboxColumn(
                    "is_win",
                    options=RESULT_OPTIONS,
                    required=True,
                ),
                "Gain / Perte (€)": st.column_config.NumberColumn("Gain / Perte (€)", format="%+.2f €"),
                "Supprimer": st.column_config.CheckboxColumn("🗑️", default=False),
            },
            key="bets_editor",
        )

        if st.button("💾 Enregistrer les modifications", type="primary"):
            updates = []
            deleted_count = 0
            for idx, r in edited.iterrows():
                fid = int(r["fixture_id"])
                if bool(r["Supprimer"]):
                    delete_bet(engine, fid)
                    deleted_count += 1
                    continue
                val_win = label_to_is_win(r["is_win"])
                mise_val = float(bets_df.loc[idx, "mise"])
                cote_val = float(bets_df.loc[idx, "cote_jouee"])
                if val_win is True:
                    pnl = round(mise_val * (cote_val - 1.0), 2)
                elif val_win is False:
                    pnl = round(-mise_val, 2)
                else:
                    pnl = None
                updates.append(
                    {
                        "fixture_id": fid,
                        "is_win": val_win,
                        "gain_perte": pnl,
                    }
                )
            if updates:
                update_bet_results(engine, updates)
            msg = "Modifications enregistrées dans Supabase !"
            if deleted_count > 0:
                msg += f" ({deleted_count} pari(s) supprimé(s))"
            st.success(msg)
            st.rerun()
