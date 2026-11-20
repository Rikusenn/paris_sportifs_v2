{{ config(
    materialized='external',
    location = 's3://api-football-710945770560-eu-west-3-an/silver/staging/' ~ this.name ~'.parquet'

    ) }}



-- Pour le format du json consulter un fichier dans team_fixture

/* Ce fichier permet d'extraire tous les matchs des 5 grands championnats et des 5 sous ligues. (10 en tout)
Les statistiques des matchs se trouvent dans stg_matchs_stats (jointure nécessaire) */


WITH fixtures_brut AS ( 
SELECT *
FROM {{ ref("source_matchs")}} 
),

fixtures_cleaned AS(

    SELECT 

        DISTINCT (fixture.id)::BIGINT AS fixture_id, -- matchs sont en doubles car on regarde tous les matchs d'une equipe 
        split_part((fixture.referee)::VARCHAR,',',1) AS  referee_fixture,
        to_timestamp((fixture.timestamp)::BIGINT) AS  date_fixture,
        (fixture.venue.name)::VARCHAR AS statdium_name,

        (league.id)::INT AS id_championnat,
        (league.name)::VARCHAR AS name_championnat,
        (league.season)::INT as season,


        (teams.home.id)::INT AS id_home_team,
        (teams.home.name)::VARCHAR AS home_team,
        (teams.home.winner)::VARCHAR is_home_winner,

        (teams.away.id)::INT AS id_away_team,
        (teams.away.name)::VARCHAR AS away_team,
        (teams.away.winner)::VARCHAR is_away_winner,

        (goals.home)::INT AS home_goal,
        (goals.away)::INT  AS away_goal,

        (score.penalty.home)::INT as home_penalty,
        (score.penalty.away)::INT as away_penalty


        FROM fixtures_brut

)

SELECT * from fixtures_cleaned