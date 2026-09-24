import os
from  dotenv import load_dotenv
import requests
import json


load_dotenv()

api_key =  os.getenv('API_FOOT_KEY')
base_url = 'https://v3.football.api-sports.io'

headers = {'x-apisports-key' : api_key}




def get_rounds(api_key=api_key,base_url=base_url,headers=headers) : 

    url = f"{base_url}/fixtures/rounds"

    parameters = {
        'league' : 39, # premeir league
        "season" : 2024,
        'dates' : "true"
    }
    response = requests.get(url,headers = headers,params = parameters)
    print(response.json())
    return response



def get_fixtures(api_key=api_key,base_url=base_url) :

    url =f"{base_url}/fixtures"

    parameters = {
        'league' : 39,        # premeir league
        'season' : 2024
    }

    response = requests.get(url,headers=headers,params= parameters)
    print(response.json())
    return response



get_fixtures()


























