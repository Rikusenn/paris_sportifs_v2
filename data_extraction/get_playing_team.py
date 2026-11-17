import os
import requests
from pathlib import Path
from dotenv import load_dotenv
import json
import pandas as pd
import time


load_dotenv()

api_key = os.getenv('API_FOOT_KEY')
base_url = 'https://v3.football.api-sports.io'

headers = {
    'x-apisports-key': api_key
}



# id des 5 grands championnats ainsi que de leurs deuxième league
LEAGUE_ID = {
   "PL" : 39,
   "Championship" : 40,
   "L1" : 61,
   "L2" : 62,
   "Bundesliga" : 78,
   "Bundesliga2" : 79,
   "La Liga" : 140,
   "Segunda División" : 141,
   "Serie A" : 135,
   "Serie B" : 136
}





# renvoie les equipes avec les id api-football des equipes qui jouent dans une league pour une saiosn donnée

def get_playing_teams(season,league_id):
    url = f"{base_url}/teams"
    params = {
        "league": league_id,      # ID de la league 
        "season": season   # Ex: 2023, 2022, etc.
    }

    try  : 
    
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()

        data = response.json()
        
        team_list = []
        for item in data.get('response', []):
            team_info = item['team']

            team_id = team_info['id']
            team_name = team_info['name']
            
            team = {
                "team_name" : team_name,
                "team_id" : team_id
            }
            team_list.append(team)

        df = pd.DataFrame(team_list,columns = ["team_name","team_id"])
        df["league_id"] = league_id
        df["season"]  = season

        return df

    except Exception as e : 
        print(f"error {league_id} {season}  {e}")

        return  pd.DataFrame(columns=["team_name", "team_id", "league_id", "season"])
    

        


# renvoie l'id des equipes qui jouent sur une période de temps (ex : 2016 à 2026)
def main() :


    playing_team = []
    for league_id in LEAGUE_ID.values() : 
        for season in range(2016,2026) :
           time.sleep(0.3)
           playing_team.append(get_playing_teams(season,league_id))

    playing_team_df = pd.concat(playing_team)


    print(f"tableau avec {len(playing_team_df)} lignes")
    playing_team_df.to_parquet(
        f"{BUCKET_NAME}/bronze/playing_team.parquet",
        engine = 'pyarrow',
        index = False
    )

     


if __name__ == '__main__' :
    main()


