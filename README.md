Projet **Data Engineering** et **Machine Learning** visant à estimer la probabilité d'**Over 2.5 buts** sur les 5 grands championnats européens (Premier League, Ligue 1, Bundesliga, Serie A, La Liga), détecter des **Value Bets** face aux cotes de  Pinnacle, et suivre une bankroll  via une interface web.

---

## 🧭 Architecture globale

Le projet suit une architecture **Medallion (Bronze → Silver → Gold)** sur **AWS S3**, orchestrée de bout en bout par **Dagster**, avec **DuckDB + dbt** pour les transformations analytiques et **Supabase (PostgreSQL)** pour la couche transactionnelle (suivi des paris).

```mermaid
flowchart LR
    API["API-Football (v3)"] -->|Extraction Python| BRONZE["AWS S3 — Bronze\n(JSON / gzip)"]
    BRONZE --> DBT["dbt + DuckDB\n(source → staging → intermediate)"]
    BRONZE --> ELO["elo_calculator.py\n(Top 5 + D2)"]
    ELO --> SILVER["AWS S3 — Silver\n(Parquet)"]
    DBT --> SILVER
    SILVER --> FE["feature_engineering.py\n(Rolling EWM sans leakage)"]
    FE --> TRAIN["train_model.py\n(LogReg → .joblib)"]
    FE --> PRED["get_prediction_upcomming.py"]
    TRAIN --> PRED
    PRED --> GOLD["AWS S3 — Gold\n(prediction_upcomming_matchs.parquet)"]
    GOLD --> UI["Streamlit (interface.py)\nScanner + Cotes live Pinnacle"]
    API -.->|/odds Pinnacle| UI
    UI <--> DB["Supabase (PostgreSQL)\nTable mes_paris & Bankroll"]
```

---

## 🛠️ Stack technique & choix d'architecture

| Brique | Outil choisi | Pourquoi ce choix ? |
| :--- | :--- | :--- |
| **Ingestion** | Python (`requests`, `boto3`) + **API-Football** | Extraction incrémentale des matchs passés +  statistiques détaillées + matchs à venir sur 7 jours pour les prédictions |
| **Stockage analytique** | **AWS S3** (Parquet) | Data Lake peu coûteux, format colonnaire rapide, découplage total entre stockage et calcul. |
| **Transformation** | **DuckDB** + **dbt-duckdb** | Transformations SQL modulaires, testables et versionnées (`source` → `staging` → `intermediate` + seed `mapping_odds`), avec lecture/écriture directe sur S3 via `httpfs`, sans coût de Data Warehouse cloud. |
| **Orchestration** | **Dagster** (`dagster-dbt`) | Approche *Software-Defined Assets* : un graphe de dépendances unifié entre les scripts Python et les modèles dbt, avec séparation claire entre le rafraîchissement quotidien et le ré-entraînement ML. |
| **Machine Learning** | `scikit-learn` (`Pipeline`, `StandardScaler`, `LogisticRegression`) | Modèle léger, rapide, interprétable |
| **Stockage transactionnel** | **Supabase (PostgreSQL)** + `SQLAlchemy` | Séparation OLAP (S3/Parquet) / OLTP (PostgreSQL) pour enregistrer les paris, saisir les résultats (`is_win`), calculer le PnL/ROI et supprimer des lignes proprement. |
| **Interface** | **Streamlit** | Scanner interactif des matchs à venir, récupération en direct des cotes **Pinnacle** (avec retry automatique sur le rate-limit API-Football), calcul automatique de la mise Kelly et suivi de bankroll. |

---

## 🧠 Choix Data Science & Stratégie de pari

### 1. Calcul d'Elo multi-divisions (`data_transformation/elo_calculator.py`)
- Calculé sur l'historique depuis 2016 en incluant **les 1ères ET 2èmes divisions** (Championship, Ligue 2, Bundesliga 2, Serie B, Segunda División) afin de calculer les elos des equipes promus meme si elles jouaient en 2ème division.
- Prend en compte l'avantage domicile (`+100` points Elo) et un facteur multiplicatif lié à l'écart de buts.

### 2. Feature Engineering (`data_science/feature_engineering.py`)
- Les statistiques par match sont « dépliées » au niveau **équipe** (domicile + extérieur) puis triées chronologiquement.
- Toutes les moyennes mobiles exponentielles (**EWM**, `span=30` par équipe et `span=60` pour la moyenne de buts de la ligue) utilisent systématiquement `.shift(1)` pour ne jamais inclure le match courant (sinon data leakage)
- **Correction d'un biais subtil** : dans les données brutes API-Football, `0` hors-jeu est encodé en `NaN`. Un `dropna()` naïf des matchs réels et biaisait les backtests. Les hors-jeu manquants sur des matchs disposant des autres stats sont explicitement imputés à `0`.
- Les 17 features finales combinent : dynamique offensive/défensive (buts, tirs totaux, tirs cadrés, tirs dans la surface), volume de passes, hors-jeu concédés (proxy de hauteur de ligne défensive), différentiel d'Elo, rythme de buts du championnat et indicateur de fin de saison (`avril–mai`).

### 3. Modèle & Calibration (`data_science/train_model.py`)
- **Régression Logistique régularisée (`C=0.05`)** avec standardisation (`StandardScaler`).

### 4. Filtrage des matchs à parier  & gestion de la bankroll(`data_science/get_prediction_upcomming.py` & `interface.py`)
- **Un seul match par équipe** : si une équipe joue deux fois dans les 7 prochains jours, seul le prochain match est prédit (le second dépendra des stats du premier).
- **Plage de cotes modèle** : `1.30 < cote_model25 < 2.00`.
- **Fourchette de Value Bet** : edge compris entre **+5 % et +15 %** (`cote_min25 = cote_model25 * 1.05`, `cote_max25 = cote_model25 * 1.15`).
  - *Pourquoi plafonner à +15 % ?* Pour limiter le *Curse of Large Edges* : lorsqu'un modèle purement statistique diverge trop fortement de Pinnacle, c'est souvent le bookmaker qui détient une information absente des données (blessure clé, rotation, météo, enjeu).
- **Mise Fractional Kelly** : **1/10 Kelly**, plafonné à **3 % de la bankroll** par pari (bankroll initiale par défaut : `50 €`), afin de réduire drastiquement le risque de drawdown.

---

## ⏱️ Orchestration Dagster

Les assets sont regroupés en **2 jobs** et **2 schedules** (fuseau `Europe/Paris`) dans `dagster_orchestrator/` :

| Job | Contenu | Fréquence |
| :--- | :--- | :--- |
| **`daily_job`** | Extraction matchs passés + matchs à venir, `dbt build`, calcul Elo, prédictions des 7 prochains jours (tout sauf le ré-entraînement). | Tous les jours à **12h00** (`0 12 * * *`) |
| **`train_model_job`** | Ré-entraînement de `logreg_over25.joblib` (`train_model_asset`). | Trimestriel — le 1er du mois tous les 3 mois à **11h00** (`0 11 1 */3 *`) |

---

## 📂 Structure du projet

```text
paris_sportifs2/
├── dagster_orchestrator/          # Orchestration Dagster (assets, jobs, schedules, definitions)
│   ├── assets.py
│   ├── definitions.py
│   ├── jobs.py
│   └── schedules.py
├── data_extraction/               # Appels API-Football → AWS S3 (Bronze)
│   ├── extract_upcoming_matchs.py
│   ├── get_matchs_stats.py
│   └── get_playing_team.py
├── data_transformation/           # Calcul du rating Elo historique & actuel
│   ├── elo_calculator.py
│   └── elo_ranking_2016.json
├── dbt_paris_sportifs/            # Projet dbt + DuckDB (S3 → Parquet Silver)
│   ├── dbt_project.yml
│   ├── profiles.yml
│   ├── seeds/mapping_odds.csv
│   └── models/
│       ├── source/                # Lecture brute depuis S3
│       ├── staging/               # Nettoyage & typage (stg_*)
│       └── intermediate/          # Jointures métier (int_*)
├── data_science/                  # Feature engineering, entraînement & inférence ML
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── get_prediction_upcomming.py
│   └── logreg_over25.joblib
├── interface.py                   # Application Streamlit (Scanner + Suivi Supabase)
├── pyproject.toml                 # Packaging editable & config Dagster
└── requirements.txt               # Dépendances Python
```

---

## 🚀 Lancer le projet soi-même

### Prérequis
- **Python 3.11+** (recommandé : `3.11`)
- Un compte **AWS** avec un bucket **S3** (région `eu-west-3` par défaut) 
- Une clé API **[API-Football](https://www.api-football.com/)** (v3)
- Un projet **[Supabase](https://supabase.com/)** (PostgreSQL gratuit) pour stocker la table `mes_paris`

### 1. Cloner le dépôt et créer l'environnement virtuel

```bash
git clone <url-du-repo>
cd paris_sportifs2

python3 -m venv .venv
source .venv/bin/activate  # macOS / Linux

pip install -r requirements.txt
pip install -e .
```

> `pip install -e .` installe les packages internes (`data_extraction`, `data_transformation`, `data_science`, `dbt_paris_sportifs`) définis dans `pyproject.toml`, ce qui permet à Dagster et aux scripts de s'importer proprement depuis la racine.

### 2. Configurer les variables d'environnement

Créez un fichier `.env` à la racine du projet, exemple dans `.env.exemple`  :

```env
# API-Football
API_FOOT_KEY=votre_cle_api_football

# AWS S3
AWS_ACCESS_KEY_ID=votre_aws_access_key
AWS_SECRET_ACCESS_KEY=votre_aws_secret_key
BUCKET_NAME=nom-de-votre-bucket-s3

# Supabase (PostgreSQL)
SUPABASE_POSTGRE_PASSWORD=votre_mot_de_passe_supabase
```

### 3. Adapter les paramètres propres à votre environnement

Avant le premier lancement, mettez à jour vos identifiants d'infrastructure aux endroits suivants :
1. **Nom du bucket S3** : remplacez le nom du bucket dans :
   - `data_transformation/elo_calculator.py`
   - `data_science/feature_engineering.py`
   - `data_science/get_prediction_upcomming.py`
   - `interface.py`
   - les modèles `dbt_paris_sportifs/models/source/` & `staging/` / `intermediate/` si le chemin S3 y est référencé.
2. **Connexion Supabase** dans `interface.py` : mettez à jour `HOST` et `USER` avec les informations de connexion *Session Pooler* (port `5432`) de votre projet Supabase. *(La table `mes_paris` est créée automatiquement au premier lancement de Streamlit.)*
3. **Profil dbt** : vérifiez `dbt_paris_sportifs/profiles.yml` (région S3 `eu-west-3`, extensions `httpfs`, `parquet`, `json`).

### 4. Tester les modèles dbt

```bash
cd dbt_paris_sportifs
dbt build
cd ..
```

### 5. Lancer l'orchestrateur Dagster

Depuis la racine du projet :

```bash
dagster dev
```

Ouvrez `http://127.0.0.1:3000` dans votre navigateur :
1. Lancez une première fois **`daily_job`** pour peupler les couches Bronze / Silver.
2. Lancez **`train_model_job`** pour entraîner et sauvegarder `data_science/logreg_over25.joblib`.
3. Relancez **`get_prediction_upcomming_asset`** (ou `daily_job`) pour générer le fichier Gold `prediction_upcomming_matchs.parquet`.
4. Activez les schedules dans l'onglet **Automation** si vous souhaitez l'exécution automatique.

### 6. Lancer l'interface Streamlit

```bash
streamlit run interface.py
```

Ouvrez `http://localhost:8501` :
- **Onglet `Matchs à venir & Saisie`** : affiche les matchs filtrés par le modèle, les cotes **Pinnacle** en direct, le signal (`🔥 VALUE BET`, `⚠️ Edge > 15 %`, `❌ Trop basse`) et pré-remplit la mise Kelly conseillée pour enregistrer un pari.
- **Onglet `Mes paris`** : tableau éditable pour renseigner les résultats (`✅ Oui` / `❌ Non`), calculer automatiquement le gain/perte, suivre le ROI/winrate et supprimer un pari en un clic.

---

## ⚠️ Avertissement & limites

- Ce projet est réalisé à des fins **d'apprentissage**  il ne constitue pas un conseil financier ou de pari.
- Les marchés de paris sportifs (en particulier Pinnacle) sont très efficients car les statistiques historiques seules ne capturent pas les compositions d'équipe de dernière minute, les blessures ou les enjeux spécifiques.
- **Pistes d'évolution** : externaliser l'ensemble des constantes S3/Supabase dans `.env`, conteneuriser la stack (Docker Compose) pour un déploiement continu sur VPS, et enrichir les features avec des données de contexte pré-match.
