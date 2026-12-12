import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os
import joblib
from data_science.feature_engineering import get_train_df
from pathlib import Path


load_dotenv()

BUCKET_NAME = "s3://api-football-710945770560-eu-west-3-an"
FILE_UPCOMMING_MATCHS = f"{BUCKET_NAME}/silver/staging/stg_upcomming_matchs.parquet"
FILE_CURRENT_ELO = f"{BUCKET_NAME}/silver/current_elo.parquet"
FILE_MATCH_STATS = f"{BUCKET_NAME}/silver/intermediate/int_matchs.parquet"
FILE_PREDICTION_UPCOMMING_MATCHS = f"{BUCKET_NAME}/gold/prediction_upcomming_matchs.parquet"




def main() : 
    upcomming_matchs = pd.read_parquet(
        FILE_UPCOMMING_MATCHS,
        engine='pyarrow'
    )




    # on predit seulement le prochain match d'une equipe.
    # Si une equipe joue plusieurs fois sur la semaine, on prend uniquement le premier match et on exclu le reste.
    upcomming_matchs = upcomming_matchs.sort_values(by='fixture_date',ascending=True)


    upcomming_only_one = []
    id_already_played = set()

    for index,row in upcomming_matchs.iterrows() : 
        if (row["home_id"] not in id_already_played) and (row["away_id"] not in id_already_played) :
            upcomming_only_one.append(row)
        id_already_played.update([row["away_id"],row["home_id"]])


    upcomming_only_one = pd.DataFrame(upcomming_only_one)

    # on récupére également l'elo actuel à jour des équipes


    current_elo = pd.read_parquet(
        FILE_CURRENT_ELO,
        engine ="pyarrow"
    )

    upcomming_matchs = pd.merge(upcomming_only_one,current_elo,left_on ="home_id",right_on="team_id")
    upcomming_matchs = upcomming_matchs.rename(columns = {"current_elo" : "home_elo"})


    upcomming_matchs = pd.merge(upcomming_matchs,current_elo,left_on="away_id",right_on ="team_id")
    upcomming_matchs = upcomming_matchs.rename(columns = {"current_elo" : "away_elo"})


    upcomming_matchs = upcomming_matchs[["fixture_id","fixture_date","league_id","home_id","away_id","home_elo","away_elo","home_team","away_team"]]

    # Maintenant on récupére tout l'historique des matchs pour calculer les rollings


    # necessaire car get_train_df concatene les matchs passés avec les upcomming_matchs
    upcomming_matchs = upcomming_matchs.rename(columns = {"fixture_date" : "date_fixture","league_id" : "id_championnat","home_id" : "id_home_team","away_id" : "id_away_team"})


    all_matchs = get_train_df(True,upcomming_matchs) # la fonction recupère les anciens matchs et concatene avec les nouveaux pour calculer les rollings


    upcomming_matchs_rolling  = all_matchs[all_matchs["is_future"] ==True].copy()




    # Prédiction des matchs

    model_path = Path(__file__).resolve().parent / "logreg_over25.joblib"
    bundle = joblib.load(model_path)

    pipeline = bundle["pipeline"]
    features = bundle["features"]



    print(upcomming_matchs_rolling )



    upcomming_matchs_rolling["proba_over25"]= pipeline.predict_proba(upcomming_matchs_rolling[features])[:,1]


    upcomming_matchs_rolling["cote_model25"] = 1/upcomming_matchs_rolling["proba_over25"]


    # La stratégie de jeu est de jouer sur les cotes comprises entre 1.5 et 2.5
    upcomming_matchs_rolling = upcomming_matchs_rolling[(upcomming_matchs_rolling["cote_model25"] > 1.3) & (upcomming_matchs_rolling["cote_model25"] <2)]

    upcomming_matchs_rolling["cote_min25"] = upcomming_matchs_rolling["cote_model25"]*1.05
    upcomming_matchs_rolling["cote_max25"] = upcomming_matchs_rolling["cote_model25"]*1.15

    upcomming_matchs_rolling.to_parquet(
        FILE_PREDICTION_UPCOMMING_MATCHS,
        engine ='pyarrow',
        index = False
    )



    return upcomming_matchs_rolling


if __name__ =="__main__" :
    main()
















    


