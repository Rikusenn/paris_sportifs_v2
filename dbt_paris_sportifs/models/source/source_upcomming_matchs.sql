{{config (materialized='table')}}


WITH upcomming_matchs_bruts AS (
    SELECT * 
    FROM {{ source("donnees_s3","upcomming_matchs_bruts") }}

)

SELECT *
FROM upcomming_matchs_bruts