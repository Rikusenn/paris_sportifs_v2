{{ config (
    materialized = 'external',
    location ='s3://api-football-710945770560-eu-west-3-an/silver/intermediate/' ~ this.name ~'.parquet'
)}}




SELECT * 
FROM {{ ref("source_elo_per_match")}}