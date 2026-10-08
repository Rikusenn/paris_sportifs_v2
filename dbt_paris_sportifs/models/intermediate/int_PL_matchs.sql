{{ config (
    materialized='external',
    location = 's3://api-football-710945770560-eu-west-3-an/silver/intermediate' ~ this.name ~'.parquet'
    
)   }}


/* 
Modèle Intermediate : Jointure des matchs de Premier League avec leurs statistiques.
Objectif : Dénormaliser les statistiques (domicile et extérieur) pour chaque match terminé 
afin de préparer les features du modèle de Machine Learning.
*/





WITH fixtures AS ( 
    SELECT *
    FROM {{ ref("stg_matchs")}}
    WHERE 
        id_championnat='39'  -- que les matchs de la premiere league
        AND date_fixture + INTERVAL '3 hours' < CURRENT_TIMESTAMP  -- On prend que les matchs terminées avec une marge de 3h
),


-- Renomage des stats pour l'equipe home. Attention, ici il y a les equipes home et away
home_fixtures_stats_renamed AS (
    SELECT COLUMNS('(.*)') AS 'home_\1'
    FROM {{ ref("stg_matchs_stats")}}
),

-- Renomage des stats pour l'equipe away. Attention, ici il y a les equipes home et away

away_fixtures_stats_renamed AS (
    SELECT COLUMNS('(.*)') AS 'away_\1'
    FROM {{ ref('stg_matchs_stats')}}
),

-- Jointure pour ajouter les equipes home.
PL_home_stats AS (
    SELECT *
    FROM fixtures f
    LEFT JOIN home_fixtures_stats_renamed home_fs
        ON 
            f.fixture_id = home_fs.home_fixture_id 
        AND f.id_home_team = home_fs.home_team_id -- dans fs on a deux lignes avec la meme fixture : home et away. condition necessaire pour home
),

-- Jointure finale pour ajouter les equipes away
PL_full_stats AS (
    SELECT * 
    FROM PL_home_stats plh
    LEFT JOIN away_fixtures_stats_renamed away_fs
        ON  
            plh.fixture_id = away_fs.away_fixture_id
        AND plh.id_away_team = away_fs.away_team_id  --  dans fs on a deux lignes avec la meme fixture : home et away. condition necessaire pour away
)


SELECT * 
FROM PL_full_stats



