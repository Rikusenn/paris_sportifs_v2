import pandas as pd
import numpy as np
import boto3
from dotenv import load_dotenv
import os
import joblib
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


load_dotenv()

BUCKET_NAME = "s3://api-football-710945770560-eu-west-3-an"
FILE_MATCH_STATS = f"{BUCKET_NAME}/silver/intermediate/int_matchs.parquet"
FILE_ELO =  f"{BUCKET_NAME}/silver/intermediate/int_elo_per_match.parquet"



# Chargement des tables depuis le S3
matchs_stats = pd.read_parquet(
   FILE_MATCH_STATS,
    engine ='pyarrow',
)


elo = pd.read_parquet(
    FILE_ELO,
    engine = 'pyarrow',

)

matchs_full_stats = pd.merge(
    matchs_stats,
    elo,
    on = 'fixture_id',
    how = 'left'
    )


matchs_full_stats["is_over_2.5"] = (matchs_full_stats["home_goal"] + matchs_full_stats["away_goal"]) > 2.5



""" Ici, pour chaque ligne on a les stats des 2 equipes : home et away. Pour du feature engineering (rolling notamment) faudrait 
déplier et créer une table avec les stats d'une UNIQUE equipe. Donc séparer home et away puis les combiner"""

home = matchs_full_stats[[
    "fixture_id", "date_fixture", "home_team_id", "season", "away_elo", 
    "home_goal", "home_shots_on_goal", "home_total_shots", "home_shots_insidebox", # home attack
    "away_goal", "away_shots_on_goal", "away_total_shots", "away_shots_insidebox",  # away attak
    "home_total_passes", 
    "away_offsides" # on prend away car ca mesure la ligne défensive de home.


]]

# 2. Ajout des colonnes de l'adversaire (home_...) dans la sélection away
away = matchs_full_stats[[
    "fixture_id", "date_fixture", "away_team_id", "season", "home_elo", 
    "away_goal", "away_shots_on_goal", "away_total_shots", "away_shots_insidebox", # away attack 
    "home_goal", "home_shots_on_goal", "home_total_shots", "home_shots_insidebox",  # home attack
    "away_total_passes",
    "home_offsides" # on prend home car ca mesure la ligne défensive d'away.


]]


# - Stats quand l'equipe = home 
home = home.rename(columns = {
    "home_team_id" : "team_id",
    "home_goal" : "attack_goals" ,
    "away_goal" : 'taken_goals',
    "away_elo" :'opponent_elo',
    "home_shots_on_goal" : "attack_shots_on",
    "away_shots_on_goal" : "taken_shots_on",
    "home_total_shots" : "attack_total_shots",
    "away_total_shots" : "taken_total_shots",
    "home_shots_insidebox" : "attack_shots_inbox",
    "away_shots_insidebox" : "taken_shots_inbox",
    "home_total_passes" : "total_passes",
    "away_offsides" :  "offsides_conceded"
      })

# - Stats quand l'equipe est Away, attention faut inverser attack et taken.
away = away.rename(columns = {
    "away_team_id" : "team_id",
    "away_goal" : "attack_goals" ,
    "home_goal" : 'taken_goals',
    "home_elo" : "opponent_elo",
    "home_shots_on_goal" : "taken_shots_on",
    "away_shots_on_goal" : "attack_shots_on",
    "home_total_shots" : "taken_total_shots",
    "away_total_shots" : "attack_total_shots",
    "home_shots_insidebox" : "taken_shots_inbox",
    "away_shots_insidebox" : "attack_shots_inbox",
    "away_total_passes" : "total_passes",
    "home_offsides" :  "offsides_conceded"   })


# important de trier par date pour le calcul des rolling, les matchs les plus récents ont plus d'impact sur les stats
team_stats = pd.concat([home,away]).sort_values(["team_id","date_fixture"],ascending=True)
team_stats = team_stats.dropna()




# feature engineering notamment pour la création de rolling features

team_stats["attack_goals_rolling"] = team_stats.groupby("team_id")["attack_goals"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())
team_stats["taken_goals_rolling"] = team_stats.groupby("team_id")["taken_goals"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())

# rolling stats tirs 
team_stats["attack_shots_on_rolling"] = team_stats.groupby("team_id")["attack_shots_on"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())
team_stats["taken_shots_on_rolling"] = team_stats.groupby("team_id")["taken_shots_on"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())

team_stats["attack_total_shots_rolling"] = team_stats.groupby("team_id")["attack_total_shots"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())
team_stats["taken_total_shots_rolling"] = team_stats.groupby("team_id")["taken_total_shots"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())

team_stats["attack_shots_inbox_rolling"] = team_stats.groupby("team_id")["attack_shots_inbox"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())
team_stats["taken_shots_inbox_rolling"] = team_stats.groupby("team_id")["taken_shots_inbox"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())


# elo rolling
team_stats["opponent_elo_rolling"] = team_stats.groupby("team_id")["opponent_elo"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())

# passes rolling
team_stats["total_passes_rolling"] = team_stats.groupby("team_id")["total_passes"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())

# offsides 
team_stats["offsides_conceded_rolling"] = team_stats.groupby("team_id")["offsides_conceded"].transform(lambda x : x.shift(1).ewm(span=30,min_periods=1).mean())


# on récupére seulement les colonnes qui vont nous servir.
team_stats = team_stats[["fixture_id",
            "team_id",
            "attack_goals_rolling",
            "taken_goals_rolling",
            "attack_shots_on_rolling",
            "taken_shots_on_rolling",
            "attack_total_shots_rolling",
            "taken_total_shots_rolling",
            "attack_shots_inbox_rolling",
            "taken_shots_inbox_rolling",
            "opponent_elo_rolling",
            "offsides_conceded_rolling",
            "total_passes_rolling"
            ]]


# Maintenant, on revient à la table initial et on calcul les métrics du matchs (et pas des équipes)
matchs_full_stats["total_goals"] = matchs_full_stats["away_goal"] + matchs_full_stats["home_goal"]

matchs_full_stats  = matchs_full_stats.sort_values(by= ["id_championnat","date_fixture"],ascending = True)
matchs_full_stats["last_60_matchs_average_goal"] = matchs_full_stats.groupby("id_championnat")["total_goals"].transform(lambda x : x.shift(1).ewm(span=60,min_periods=1).mean())

matchs_full_stats["diff_elo"] =np.abs(matchs_full_stats["home_elo"] -matchs_full_stats["away_elo"])
matchs_full_stats["is_late_season"] = matchs_full_stats["date_fixture"].dt.month.isin([4,5])


# et on fait une jointure sur les deux tables pour réunir toutes les infos"
final_df  = matchs_full_stats[["fixture_id","date_fixture","id_home_team","home_team","id_away_team","season","is_over_2.5","last_60_matchs_average_goal","diff_elo","home_elo",'away_elo',"is_late_season"]]

# jointure team home puis rename des variables car sinon doublons avec les variables away

final_df = pd.merge(final_df,team_stats,left_on=['fixture_id',"id_home_team"],right_on = ["fixture_id","team_id"],how='left')


final_df = final_df.rename(columns={
    "attack_goals_rolling" : "home_attack_goals_rolling",
    "taken_goals_rolling" : "home_taken_goals_rolling",
    "attack_shots_on_rolling" : "home_attack_shots_on_rolling",
    "taken_shots_on_rolling" : "home_taken_shots_on_rolling",
    "attack_total_shots_rolling" : "home_attack_total_shots_rolling",
    "taken_total_shots_rolling" : "home_taken_total_shots_rolling",
    "attack_shots_inbox_rolling" : "home_attack_shots_inbox_rolling",
    "taken_shots_inbox_rolling" : "home_taken_shots_inbox_rolling",
    "opponent_elo_rolling" : "home_opponent_elo_rolling",
    "offsides_conceded_rolling" : "home_offsides_conceded_rolling",
    "total_passes_rolling" : "home_total_passes_rolling"
})

# jointure team away

final_df = pd.merge(final_df,team_stats,left_on=['fixture_id',"id_away_team"],right_on = ["fixture_id","team_id"],how='left')

final_df = final_df.rename(columns={
    "attack_goals_rolling" : "away_attack_goals_rolling",
    "taken_goals_rolling" : "away_taken_goals_rolling",
    "attack_shots_on_rolling" : "away_attack_shots_on_rolling",
    "taken_shots_on_rolling" : "away_taken_shots_on_rolling",
    "attack_total_shots_rolling" : "away_attack_total_shots_rolling",
    "taken_total_shots_rolling" : "away_taken_total_shots_rolling",
    "attack_shots_inbox_rolling" : "away_attack_shots_inbox_rolling",
    "taken_shots_inbox_rolling" : "away_taken_shots_inbox_rolling",
    "opponent_elo_rolling" : "away_opponent_elo_rolling",
    "offsides_conceded_rolling" : "away_offsides_conceded_rolling",
    "total_passes_rolling" : "away_total_passes_rolling"
})


final_df = final_df.dropna()



def model_training(training_df) :

    FEATURES = ['last_60_matchs_average_goal', 'diff_elo',
     'home_attack_goals_rolling', 'home_taken_goals_rolling',
       'home_attack_total_shots_rolling', 'home_taken_total_shots_rolling',
       'away_attack_goals_rolling',
       'away_taken_goals_rolling', 'away_attack_shots_on_rolling',
       'away_attack_total_shots_rolling',
       'away_taken_total_shots_rolling',
       'away_taken_shots_inbox_rolling',
       "home_offsides_conceded_rolling","home_total_passes_rolling",
       "away_offsides_conceded_rolling","away_total_passes_rolling",
       "is_late_season"
    ]
    TARGET  = "is_over_2.5"

    X_train = training_df[FEATURES]
    y_train = training_df[TARGET]

    pipeline = Pipeline(
        [
            ("scaler",StandardScaler()),
            ("model", LogisticRegression(C=0.05))
        ]
    )
    pipeline.fit(X_train,y_train)
    joblib.dump({"pipeline" : pipeline,"features" : FEATURES},"logreg_over25.joblib")



    """  Pour afficher les poids
    poids = pipeline["model"].coef_[0]
    print(pd.DataFrame( {"feature" : X_train.columns, "poids" : poids}).sort_values(by="poids",ascending=False))
    """


model_training(final_df)











