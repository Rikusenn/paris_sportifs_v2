import pandas as pd 
import json
import os
from dotenv import load_dotenv
import requests
import time
import boto3
import gzip
import duckdb as db

load_dotenv()

API_KEY  = os.getenv("API_FOOT_KEY")
BASE_URL  = 'https://v3.football.api-sports.io'
HEADERS = {'x-apisports-key' : API_KEY}

CURRENT_SEASON = 2026  # mettre a jour tous les ans.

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

BUCKET_NAME = os.getenv('BUCKET_NAME')
#AWS_ACCES_KEY_ID = os.getenv("AWS_ACCES_KEY_ID")
#AWS_SECRET_ACCESS_KEY  = os.getenv('AWS_SECRET_ACCESS_KEY')






# entree : league, season,
# requete api pour obtenir toutues les fixtures (id), le score et les equipes home/away pour une saison entière d'une ligue en particulier
# sortie : reponse api en brut et les fixtures_id des matchs de la saison pour une ligue en particulier. fixture_id utile pour une 2eme requete API afin d'avoir des stats plus détaillées sur le match
# Note : Utilisation

def get_matchs(season,league_id,base_url = BASE_URL,headers = HEADERS) : 

    url = f"{base_url}/fixtures"
    
    parameters = {
        "league" : league_id,
        "season" : season,
        "status" : 'FT'  # Nous récupérons la data que des matchs terminés.
    }
    fixture_ids = []
    data  = {}

    try : 
        
        response = requests.get(headers=headers,params=parameters,url=url)
        response.raise_for_status()

        data = response.json()


        # Protection "Faux 200 (ok) notamment à cause de la limite API"
        if data.get("errors"):
            print(f" Erreur API sur matchs {league_id} {season}: {data['errors']}")
            return data, []


        # recupération des fixtures id
        for match in data.get("response", []):
            fixture_id = match.get("fixture", {}).get("id")
            if fixture_id: # verifie si l'id existe
                fixture_ids.append(fixture_id)
       
    
    except Exception as e : 
        print(f"Error {league_id} {season} {e}")

    return data,fixture_ids



# entree : fixture_id
# requete api pour récuperer les stats de la fixture_id
# sortie : statistiques bruts sur le  matchs
def get_matchs_stats(fixture_id,base_url = BASE_URL) :

    url = f"{base_url}/fixtures/statistics"

    parameters = {
        "fixture" : fixture_id
    }

    data  = {}
    

    try : 

        response = requests.get(url,params=parameters,headers=HEADERS)
        response.raise_for_status()
        data = response.json()

        # Protection "Faux 200 OK"
        if data.get("errors"):
             print(f"Erreur API sur stats match {fixture_id} : {data['errors']}")
    
    except Exception as e : 
         print(f"Error {fixture_id} {e}")

    return data
    



# faudrait récupérer les parquets avec les matchs traités afin de seulement requeter les matchs non traités.


def main() : 

    """ Stratégie : Bouclage (requete api) pour obtenir les fixtures id de tous les matchs d'une saison pour une league donnée
            Puis pour chaque matchs dans les 5 grands championnats (pas les 2eme ligues, on a besoin seulement du score pour le calcul elo)
            On fait une seconde requete api avec la fixture_id pour obtenir les stats avancées.

        Stockage :  des requetes api à l'états bruts dans des jsonl sur AWS. 
            1 fichier = matchs des 5 championnats pour 1 seule saison
            1 ligne = 1 match

         Limite API : 7500 daily pour la version payante (premier tiers). 


    """

    s3 = boto3.client("s3")


    
    query_fixture_id = f"""
        SELECT (fixture::JSON).id as fixture_id
        FROM read_json_auto('s3://{BUCKET_NAME}/bronze/saisons/*/matchs.jsonl')
    """

    con = db.connect()

    fixture_treated = []

    try : 
        fixture_treated  = con.execute(query_fixture_id).df()
        fixture_treated  = [ int(x) for x in fixture_treated["fixture_id"].tolist()]  # fixtures_id deja traités et stockés dans AWS.
    except Exception as e : 
        print(f"ERROR {e}")
        print("Aucune historique trouvée")

    con.close()





    for season in range(2016,CURRENT_SEASON+1) : 
        print(f"Saison en cours {season}")

        jsonl_season_matchs = ""
        jsonl_season_matchs_stats = ""
        for league_id in LEAGUE_ID.values() : 

            print(f"Traitement de la league {league_id}")

            data_matchs,fixture_ids = get_matchs(season,league_id) 
            time.sleep(0.15) # Pour éviter les limites API
            for match in data_matchs.get("response",[]) :  # une ligne = un match  car la on a tous les matchs d'une saison pour une league donnée.
                jsonl_season_matchs += json.dumps(match) + "\n"



            if  league_id in [39,61,78,140,135] :   # on a besoin que des stats des 5 grands chammpionnats pour la prédiction. Les championnats secondaires c'est pour le calcul d'elo et get_matchs suffit
                    for fixture_id in fixture_ids : 
                        if fixture_id not in fixture_treated : 
                            data_stats = get_matchs_stats(fixture_id)
                            jsonl_season_matchs_stats += json.dumps(data_stats) + "\n"
                            time.sleep(0.2)  # Pour éviter les limites API



        # Stockage des requetes API sur les matchs
        if jsonl_season_matchs : # s'il y a des nouveaux matchs

            s3.put_object(
                Bucket = BUCKET_NAME,
                Key = f"bronze/saisons/{season}/matchs.jsonl",
                Body  = jsonl_season_matchs
                )

            print(f" Matchs {season} uploades sur S3.")


           # Stockage des requetes API concernant les statistiques des matchs.
        if jsonl_season_matchs_stats :  # s'il y a des nouveaux fixtures.


            chemin_s3 = f"bronze/saisons/{season}/matchs_stats.jsonl"
            jsonl_fichier_existant = ""


            try : 
                response = s3.get_object(Bucket = BUCKET_NAME, Key = chemin_s3)
                jsonl_fichier_existant = response['Body'].read().decode('utf-8')

            except Exception as e : 
                pass

            # Concaténation des fixtures deja traités et des nouveaux.
            if jsonl_fichier_existant : 
                new_jsonl_season_matchs_stats = jsonl_fichier_existant + jsonl_season_matchs_stats 
            else : 
                new_jsonl_season_matchs_stats = jsonl_season_matchs_stats 


            s3.put_object(
                Bucket = BUCKET_NAME,
                Key = f"bronze/saisons/{season}/matchs_stats.jsonl",
                Body = new_jsonl_season_matchs_stats 
            )
            print(f" Match stats {season} uploadées sur S3.")




if __name__ == '__main__' :
    main()
    

        



        







    
    




