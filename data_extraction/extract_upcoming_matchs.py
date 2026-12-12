import json
import requests
from dotenv import load_dotenv
import os
import pandas as pd
import boto3
from datetime import date,timedelta


API_KEY  = os.getenv("API_FOOT_KEY")
BASE_URL  = 'https://v3.football.api-sports.io'
HEADERS = {'x-apisports-key' : API_KEY}

CURRENT_SEASON = 2026

BUCKET_NAME = os.getenv("BUCKET_NAME")


LEAGUE_ID = {
   "PL" : 39,
   "L1" : 61,
   "Bundesliga" : 78,
   "La Liga" : 140,
   "Serie A" : 135,
}


def get_upcomming_match(season,league_id,date_from,date_to,) :
    url = f"{BASE_URL}/fixtures"
    parameters = {
        "league" : league_id,
        "season" : season,
        "status" : "NS",  # NS  = not started afin de recup les prochains matchs.
        "to" : date_to,
        "from" : date_from
    }


    try : 
        response = requests.get(headers=HEADERS,params=parameters,url=url)
        response.raise_for_status()

        data = response.json()


        # Protection "Faux 200 (ok) notamment à cause de la limite API"
        if data.get("errors"):
            print(f" Erreur API sur matchs {league_id} {season}: {data['errors']}")
            return data, []
        

    except Exception as e : 
        print(f"Error {league_id} {season} {e}")

    
    return data



def main() : 
    today = date.today().isoformat()
    next_week = (date.today() + timedelta(days = 7)).isoformat()

    upcomming_match = []
    for league_id in LEAGUE_ID.values() :
        upcomming_match.append(get_upcomming_match(CURRENT_SEASON,league_id,today,next_week))


    jsonl_upcomming_match = "\n".join(json.dumps(item,ensure_ascii=False) for item in upcomming_match)

    s3  = boto3.client("s3")

    s3.put_object(
        Bucket = BUCKET_NAME,
        Key  = f"bronze/saisons/{CURRENT_SEASON}/upcomming_matchs/{today}.jsonl",
        Body = jsonl_upcomming_match
    )


    s3.put_object(
        Bucket = BUCKET_NAME,
        Key  = f"bronze/saisons/{CURRENT_SEASON}/upcomming_matchs/latest.jsonl",
        Body = jsonl_upcomming_match
    )





if __name__ == '__main__' :
    main()







