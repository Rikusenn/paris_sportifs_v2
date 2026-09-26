{{ config(materialized ='table') }}

with source as (
    select * from {{ source("donnees_s3",'matchs_stats_bruts')}}
),


fixtures_stats as (
    SELECT *
    FROM source
)

SELECT * FROM fixtures_stats




