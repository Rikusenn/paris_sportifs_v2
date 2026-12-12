import json 
import pandas as pd
from pathlib import Path
import boto3
from dotenv import load_dotenv
import os
from datetime import date




BUCKET_NAME = 'api-football-710945770560-eu-west-3-an'
PATH_STG_MATCHS= "silver/staging/stg_matchs.parquet"   # en prod faudra utiliser le fichier stocké sur aws.
PATH_AWS_ELO = 'silver/source/elo_per_matchs.parquet'
DEFAULT_ELO = 1500
ID_CHAMPIONAT = [39,40,61,62,78,79,140,141,135,136] # championnats qui nous intéresse. Exclusion de la LDC ect...



   


# fonction calcul d'elo en prenant en compte home/away et la diff de buts.

def elo_calculator(home_elo,away_elo,goals_home,goals_away, K = 20) : 
    diff_goals = goals_home - goals_away # diff buts

    if diff_goals > 0 : 
        win_home = 1 
    elif diff_goals < 0 : 
        win_home = 0
    else : 
        win_home = 0.5
    
    win_away = 1 - win_home
    elo_home_with_bonus  = home_elo + 100  # 62-64% de chances pour les equipes à domicile de remporter.  1/(1+10**(-100/400)) = 0.62

    abs_diff = abs(diff_goals) 
    if abs_diff <= 1 : 
        G = 1 
    elif abs_diff == 2 : # 50% en + d'elo si 2 buts d'ecarts et bonus croit en ln en fct du nb de buts.
        G = 1.5
    else : 
        G =  (11 + abs_diff)/8
    
    

    proba_victory_home = 1/(1+ 10**((away_elo - elo_home_with_bonus)/400)) # estimation selon l'elo.
    proba_victory_away  = 1 - proba_victory_home

    home_new_elo = home_elo + K*G*(win_home - proba_victory_home) # nouveau elo
    away_new_elo = away_elo + K * G * (win_away - proba_victory_away ) # nouveau elo

    return  home_new_elo, away_new_elo



"""  Chargement de l'elo en 2016. La strat c'est utiliser un dico avec elo de chaque equipe
Puis le mettre a jour et compléter les elos du df pour chaque match en se basant sur le dico.
"""

def process_matchs() :
    elo_path = Path(__file__).resolve().parent / "elo_ranking_2016.json"
    initial_elo = pd.read_json(elo_path,orient='index')
    initial_elo = initial_elo.rename(columns  ={0 : 'elo'})
    current_elo = initial_elo["elo"].to_dict()

    all_matchs =  pd.read_parquet(
        f"s3://{BUCKET_NAME}/{PATH_STG_MATCHS}",
        engine = 'pyarrow'
    )


    #all_matchs.isna().sum()
    # is_home_winner et is_away_winner sont nuls alors c'est un match nul.


    all_matchs = all_matchs[all_matchs["id_championnat"].isin(ID_CHAMPIONAT)]  # Les 5 grands championnats et leur deuxieme league. (total 10 leagues)
    all_matchs = all_matchs[all_matchs['date_fixture'].dt.date < date.today()] # match terminé

    all_matchs = all_matchs.dropna(subset="home_goal")
    all_matchs = all_matchs.dropna(subset="away_goal")


    all_matchs = all_matchs[["fixture_id",'date_fixture','id_championnat','id_home_team','id_away_team','home_team','away_team','home_goal','away_goal']]
    all_matchs = all_matchs.sort_values(by='date_fixture',ascending=True).reset_index(drop=True)





    # liste qu'on va utiliser pour ajouter les colonnes au df
    home_elo_list = []
    away_elo_list = []


    for index, row in all_matchs.iterrows() :
        home_id = row['id_home_team']
        away_id  = row["id_away_team"]

        home_elo = current_elo.get(home_id,DEFAULT_ELO)
        away_elo = current_elo.get(away_id,DEFAULT_ELO)

        home_elo_list.append(home_elo)
        away_elo_list.append(away_elo)



        goals_home = row["home_goal"]
        goals_away  = row["away_goal"]

        home_new_elo,away_new_elo = elo_calculator(home_elo,away_elo,goals_home,goals_away)

        current_elo[home_id] = home_new_elo
        current_elo[away_id] = away_new_elo

    all_matchs['home_elo'] = home_elo_list
    all_matchs['away_elo'] = away_elo_list



    elo_per_match = all_matchs[["fixture_id",'home_elo','away_elo']]


    bucket_name = 'api-football-710945770560-eu-west-3-an'

    elo_per_match.to_parquet(
        f"s3://{bucket_name}/{PATH_AWS_ELO}",
        engine = 'pyarrow',
        index=False
    )
    print(f"Elo uploaded in S3  s3://{bucket_name}/{PATH_AWS_ELO}")


    current_elo_df = pd.DataFrame(list(current_elo.items()),columns=["team_id","current_elo"])

    current_elo_df.to_parquet(
        f"s3://{bucket_name}/silver/current_elo.parquet",
        engine ='pyarrow',
        index = False
    )

    print(f"current_elo uploaded in S3  s3://{bucket_name}/silver/current_elo.parquet")




def main() : 
    load_dotenv()
    process_matchs()
    


if __name__ == '__main__' : 
    main()



