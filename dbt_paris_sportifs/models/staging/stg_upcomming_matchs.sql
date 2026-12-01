{{ config(
    materialized='view' 
    )
 }}



 WITH upcomming_matchs_bruts AS (
    SELECT *
    FROM {{ ref("source_upcomming_matchs") }}
 )


 SELECT 