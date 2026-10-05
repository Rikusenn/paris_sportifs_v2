import os
from dotenv import load_dotenv
import boto3
from pathlib import Path
import json


current_dir = Path(__file__).resolve().parent
env_path = current_dir.parent / '.env'
load_dotenv(dotenv_path = env_path)


AWS_KEY = os.getenv('AWS_KEY')
AWS_SECRET_KEY = os.getenv('AWS_SECRET_KEY')


s3 = boto3.client("s3") # boto3 récupére dictement l'acces key et la private depuis le .env 


bucket_name = 'api-football-710945770560-eu-west-3-an'
aws_path = "silver/stg_matchs.parquet"
local_path = "stg_matchs.parquet"



try : 
    print("Téléchargement en cours...")
    s3.download_file(bucket_name,aws_path,local_path)
    print(f"Succes, fichier {aws_path} téléchargé")

except Exception as e : 
    print(f"Erreur  {e}")
