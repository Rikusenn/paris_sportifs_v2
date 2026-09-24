import os
import requests
from pathlib import Path
from dotenv import load_dotenv
import json

# Chargement du .env depuis le répertoire parent
current_dir = Path(__file__).resolve().parent
env_path = current_dir.parent / '.env'
load_dotenv(dotenv_path=env_path)

api_key = os.getenv('API_FOOT_KEY')
base_url = 'https://v3.football.api-sports.io'

headers = {
    'x-apisports-key': api_key
}


# renvoie les equipes avec les id api-football des equipes qui jouent dans une league pour une sasiosn donnée

def get_championship_teams(season):
    url = f"{base_url}/teams"
    params = {
        "league": 40,      # ID de la Championship (D2 anglaise)
        "season": season   # Ex: 2023, 2022, etc.
    }
    
    response = requests.get(url, headers=headers, params=params)
    data = response.json()
    
    teams_dict = {}
    print(f"--- Équipes de Championship (Saison {season}) ---")
    for item in data.get('response', []):
        team_info = item['team']
        team_id = team_info['id']
        team_name = team_info['name']
        teams_dict[team_name] = team_id
        print(f"'{team_name}': {team_id}")
        
    return teams_dict




# chosir le range des années souhaités
for i in range(2016,2027) : 
    file_path = f"second_league_teams/{i}.json"
    with open(file_path,"w",encoding='utf-8') as f :
     json.dump(get_championship_teams(i),f,ensure_ascii=False,indent=4)