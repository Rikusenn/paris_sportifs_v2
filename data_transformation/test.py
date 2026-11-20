import pandas as pd
import duckdb as db
from dotenv import load_dotenv
from pathlib import Path
import os



current_dir = Path(__file__).resolve().parent
env_path = current_dir.parent / '.env'
load_dotenv(dotenv_path = env_path)


AWS_ACCESS_KEY_ID =  os.getenv('AWS_ACCESS_KEY_ID')
AWS_SECRET_ACCESS_KEY = os.getenv('AWS_SECRET_ACCESS_KEY')
bucket_name = 'api-football-710945770560-eu-west-3-an'




conn = db.connect("database.duckdb")


conn.execute("LOAD httpfs ;")


conn.execute(f"""
    CREATE SECRET (
             TYPE S3,
            KEY_ID '{AWS_ACCESS_KEY_ID}',
            SECRET '{AWS_SECRET_ACCESS_KEY}',
            REGION 'eu-west-3'
    );         
             """)



query = f""" 
    WITH raw_data AS (
        SELECT unnest(response) AS team_fixtures
        FROM read_json_auto('s3://{bucket_name}/bronze/saisons/*/team_fixtures/*.json')
    )
    SELECT *
    FROM raw_data
"""





df  = conn.sql(query).df()
print(df.iloc[0])


conn.close()