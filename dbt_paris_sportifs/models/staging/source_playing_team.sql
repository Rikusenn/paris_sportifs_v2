{{ config(materialized='table')}}



WITH source AS(
    SELECT *
    FROM {{ source('donnees_s3','playing_team_bruts')}}
),

playing_team AS (
    SELECT *
    FROM source
)

SELECT *
FROM  playing_team

