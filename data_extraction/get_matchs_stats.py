import pandas as pd 
import json
import os
from dotenv import load_dotenv
import requests
from pathlib import Path
import time


# load fichier d'env depuis le repertoire parent 
current_dir = Path(__file__).resolve().parent
env_path = current_dir.parent / '.env'
load_dotenv(dotenv_path = env_path)


api_key =  os.getenv('API_FOOT_KEY')



base_url = 'https://v3.football.api-sports.io'

headers = {'x-apisports-key' : api_key}



# entree : league, season, team_id
# requete api pour obtenir toutues les fixtures (id), le score et les equipes home/away
# sortie : stockage en json des fixtures et récupérations des fixtures id afin d'avoir les stats des matchs via requete api 

def get_fixture_id(season,team_id,base_url = base_url,headers = headers) : 

    url = f"{base_url}/fixtures"
    
    parameters = {
        "team" : team_id,
        "season" : season
    }
    response = requests.get(headers=headers,params=parameters,url=url)
    data = response.json()


    # recupération des fixtures id
    fixture_ids = []
    for match in data.get("response", []):
        fixture_id = match.get("fixture", {}).get("id")
        if fixture_id: # verifie si l'id existe
            fixture_ids.append(fixture_id)

    #stockage de la requete api dans le dossier saison et en fonction de l'année 
            
    file_path = f"data_extraction/saisons/{season}/team_fixtures/{team_id}.json"
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
        


    print(f"Nombre de fixtures trouvés : {len(fixture_ids)}")
    return fixture_ids






# entree : fixture_id et season 
# requete api pour récuperer les stats de la fixture_id
# sortie : stockage json des stats des deux équipes de la fixture
def get_fixture_stats(fixture_id,season,base_url = base_url) :

    url = f"{base_url}/fixtures/statistics"

    parameters = {
        "fixture" : fixture_id
    }

    response = requests.get(url,params=parameters,headers=headers)

    # si il y a une erreur je suis prevenu.
    if response.status_code !=200 : 
        print(f"erreur with {fixture_id} ") 
    data = response.json()

    # avoir bien créer les dossiers seasons, fixtures_stats  pour sauvegarder au format json
    file_path = f"data_extraction/saisons/{season}/fixtures_stats/{fixture_id}.json"
    with open (file_path,"w",encoding='utf-8') as f :
        json.dump(data,f,ensure_ascii=False,indent=4)
    
    return 0
    








# Recuperation des fixtures et des stats des fixtures pour chaque equipe pour une saison donnée

"""
f_PL = "premier_league_teams"
f_SL = "second_league_teams"


# creation d'une liste pour ne pas compter les fixtures ne double car je boucle sur les équipes --> fixture compté deux fois sinon
all_fixtures_id = []
for annee in range(2021,2027):

    # pour une année, on récupérer les id des équipes qui jouent dans la PL
    with open(f"{f_PL}/{annee}.json","r",encoding='utf-8') as f : 
        PL_team_ids =  json.load(f)

    
    for team_id in PL_team_ids.values() :
        # récupération des fixtures sur la saisons d'une equipe et de son id pour ensuite faire une requete et obtenir les stats du match.
        PL_fixtures_id = get_fixture_id(annee,team_id)
        for fixture_id in PL_fixtures_id : 
            if fixture_id not in all_fixtures_id :  # si la fixture n'a pas deja été traité
                get_fixture_stats(fixture_id,annee)  # requete api pour récupérer les stats
                all_fixtures_id.append(fixture_id)
                print(f"{fixture_id} added to {annee}")
                time.sleep(0.5) # pour respecter les limites API



     # pour une année, on récupérer les id des équipes qui jouent dans la SL
    with open(f"{f_SL}/{annee}.json","r",encoding='utf-8') as f : 
        SL_team_ids =  json.load(f)

    for team_id in SL_team_ids.values():
        # récupération des fixtures sur la saisons d'une equipe et de son id pour ensuite faire une requete et obtenir les stats du match.
        SL_fixtures_id = get_fixture_id(annee,team_id)
        for fixture_id in SL_fixtures_id : 
            if fixture_id not in all_fixtures_id :  # si la fixture n'a pas deja été traité
                get_fixture_stats(fixture_id,annee) # requete api pour récupérer les stats
                all_fixtures_id.append(fixture_id)
                print(f"{fixture_id} added to {annee}") # pour respecter les limites API
                time.sleep(0.5)
    print( f"{annee} done")

 """
   


# le but est de récuperer les fixtures des équipes et des stats des matchs.
with open("data_extraction/all_team_from_2016.json","r",encoding='utf-8') as f :
    all_team = json.load(f)


for annee in range(2016,2027):

    dossier_team_fixtures = f"./data_extraction/saisons/{annee}/team_fixtures"
    treated_teams = [chemin.stem for chemin in Path(dossier_team_fixtures ).iterdir() if chemin.is_file()] # toutes les equipes deja traités donc on skip.
    treated_teams = [int(x) for x in treated_teams]

    dossier_fixtures_stats = f"./data_extraction/saisons/{annee}/fixtures_stats"
    treated_fixtures = [chemin.stem for chemin in Path(dossier_fixtures_stats ).iterdir() if chemin.is_file()] # toutes les fixtures deja traités donc on skip
    treated_fixtures = [int(x) for x in treated_fixtures]

  

    for team_id in all_team.values() : # bouclage sur toutes les équipes qui ont joués entre 2016 et 2026.
        if team_id not in treated_teams : 
        # récupération des fixtures sur la saisons d'une equipe et de son id pour ensuite faire une requete et obtenir les stats du match.
            fixtures_id = get_fixture_id(annee,team_id)
            for fixture_id in fixtures_id : 
                if fixture_id not in treated_fixtures:  # si la fixture n'a pas deja été traité
                    get_fixture_stats(fixture_id,annee)  # requete api pour récupérer les stats
                    treated_fixtures.append(fixture_id)
                    print(f"{fixture_id} added to {annee}")
                    time.sleep(0.5) # pour respecter les limites API
    
    




