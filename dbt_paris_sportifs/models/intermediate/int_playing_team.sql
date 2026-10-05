{{ config (
    materialized='external',
    location = 's3://api-football-710945770560-eu-west-3-an/silver/' ~ this.name ~'.parquet'
    
)   }}

WITH playing_teams_bruts AS (
    SELECT * 
    FROM  {{ ref("source_playing_team")}}
),

unpivoted_data AS (
    UNPIVOT playing_teams_bruts  -- unpivot sert a transformer les colonnes en ligne : une ligne avec les id des equipes en plusieurs lignes pour une equipe et une année donnée
    ON COLUMNS(* EXCLUDE (filename))
    INTO 
        NAME team_name
        VALUE team_id
)


SELECT 
    team_id::INT as team_id,
    team_name,
    regexp_extract(filename, 'bronze/([^/]+)_teams', 1) AS league,  -- Extrait premier_league ou second_league
    regexp_extract(filename, '(\d{4})\.json', 1)::INT AS season_year -- Extrait de la saison
    FROM unpivoted_data
    WHERE team_id IS NOT NULL



