import boto3
import duckdb as db
import pandas as pd
import json
import os
from dotenv import load_dotenv



load_dotenv()

BUCKET_NAME = os.getenv("BUCKET_NAME")


con  = db.connect()


query = f"""
    SELECT (fixture::JSON).id as fixture_id
    FROM read_json_auto('s3://{BUCKET_NAME}/bronze/saisons/*/matchs.jsonl')
"""


df = con.execute(query).df()

print(df["fixture_id"].tolist())



