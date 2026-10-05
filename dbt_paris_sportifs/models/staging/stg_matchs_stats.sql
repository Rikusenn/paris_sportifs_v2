{{ config (materialized='view') }}


WITH fixtures_stats_bruts AS (
    SELECT 
        parameters.fixture AS fixture_id,
        unnest(response) as team_stats  {# premier unnest pour séparer les equipes avec leur stats#}

    FROM  {{ ref("source_matchs_stats")}}
    WHERE results > 0

),

stats_extractions AS
(SELECT 
    fixture_id,
    (team_stats.team.id)::INT as team_id,
    unnest(team_stats.statistics) AS stats  {# deuxieme unnset pour séparer chaque stats#}
FROM fixtures_stats_bruts ),


all_stats_match AS 
(
    SELECT 

    fixture_id,
    team_id,

    -- La possession de balle et les % de passes contiennent un symbole "%". 
    -- Le REPLACE est appliqué partout pour sécuriser la conversion en INT car duckdb va vite et ne lit pas le when=
    -- MAX sinon aurait une liste de valeur du type [5,NULL,NULL,...]

    MAX(CASE WHEN stats.type = 'Shots on Goal' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS shots_on_goal,
    MAX(CASE WHEN stats.type = 'Shots off Goal' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS shots_off_goal,
    MAX(CASE WHEN stats.type = 'Total Shots' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS total_shots,
    MAX(CASE WHEN stats.type = 'Blocked Shots' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS blocked_shots,
    MAX(CASE WHEN stats.type = 'Shots insidebox' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS shots_insidebox,
    MAX(CASE WHEN stats.type = 'Shots outsidebox' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS shots_outsidebox,
    MAX(CASE WHEN stats.type = 'Fouls' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS fouls,
    MAX(CASE WHEN stats.type = 'Corner Kicks' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS corner_kicks,
    MAX(CASE WHEN stats.type = 'Offsides' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS offsides,
    MAX(CASE WHEN stats.type = 'Yellow Cards' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS yellow_cards,
    MAX(CASE WHEN stats.type = 'Red Cards' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS red_cards,
    MAX(CASE WHEN stats.type = 'Goalkeeper Saves' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS goalkeeper_saves,
    MAX(CASE WHEN stats.type = 'Total passes' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS total_passes,
    MAX(CASE WHEN stats.type = 'Passes accurate' THEN (REPLACE(stats.value::VARCHAR, '%', ''))::INT END) AS passes_accurate,
        

   -- On enlève d'abord le '%' puis les guillemets '"' avant de convertir en entier car ce sont des STRING contrairement aux stats d'en HAUT.
    MAX(CASE WHEN stats.type = 'Ball Possession' THEN (REPLACE(REPLACE(stats.value::VARCHAR, '%', ''), '"', ''))::INT END) AS possession_percent,
    MAX(CASE WHEN stats.type = 'Passes %' THEN (REPLACE(REPLACE(stats.value::VARCHAR, '%', ''), '"', ''))::INT END) AS passes_percent,

    MAX(case WHEN stats.type ='expected_goals'  THEN (REPLACE(REPLACE(stats.value::VARCHAR,'%',''),'"',''))::FLOAT END) AS expected_goals,
    MAX(case WHEN stats.type ='goals_prevented'  THEN (REPLACE(REPLACE(stats.value::VARCHAR,'%',''),'"',''))::FLOAT END) AS goals_prevented


    FROM stats_extractions

    -- A cause du unnest dans stats_extractions. l'applatissmenet crée autant de lignes que de stats avec le meme fixture et team id
    GROUP BY 
        fixture_id,
        team_id

)

-- Table avec chaque fixture id (en double car 2 team) avec les stats d'une des 2 equipes pour le match par ligne 
SELECT * 
FROM all_stats_match