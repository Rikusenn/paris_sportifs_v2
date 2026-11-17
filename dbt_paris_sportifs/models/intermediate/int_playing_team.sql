{{ config (
    materialized='external',
    location = 's3://api-football-710945770560-eu-west-3-an/silver/intermediate/' ~ this.name ~'.parquet'
    
)   }}

WITH playing_teams_bruts AS (
    SELECT * 
    FROM  {{ ref("source_playing_team")}}
)

SELECT 
    DISTINCT(team_id),
    team_name,
    league_id
FROM  playing_teams_bruts






