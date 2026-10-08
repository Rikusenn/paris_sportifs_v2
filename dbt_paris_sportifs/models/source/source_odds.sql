{{ config(materialized='table')}}


WITH source AS (
    SELECT *
    FROM {{ source('donnees_s3','odds_bruts')}}
)


SELECT * 
FROM source