{{ config(materialized ='table') }}

with source as (
    select * from {{ source("donnees_s3",'matchs_bruts')}}
),


fixtures as (
    SELECT *
    FROM source
)

SELECT * FROM fixtures




