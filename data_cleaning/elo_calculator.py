import json 
import pandas as pd
from pathlib import Path
import boto3
from dotenv import load_dotenv
import os


current_dir = Path(__file__).resolve().parent
env_path = current_dir.parent/ '.env'
load_dotenv(dotenv_path = env_path)

AWS_KEY = os.getenv('AWS_KEY')
AWS_KEY_SECRET = os.getenv('AWS_KEY_SECRET')

bucket_name = 'api-football-710945770560-eu-west-3-an'
path = "silver/stg_matchs.parquet"




inital_elo = pd.read_json("elo_ranking_2016.json",orient='index')

#all_matchs = pd.read_parquet(f's3://{bucket_name}/{path}')  # extraire les matchs directement du s3
all_matchs =  pd.read_parquet('stg_matchs.parquet')

print(all_matchs)





