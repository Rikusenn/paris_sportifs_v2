{{ config(materialized= 'table') }}


WITH source AS (
    SELECT * 
    FROM {{ source("donnees_s3","elo_per_match_bruts")}}
)


SELECT * 
FROM source


