{{ config(
    materialized='external',
    location = 's3://api-football-710945770560-eu-west-3-an/silver/' ~ this.name ~ '.parquet'
) }}



-- Pour le format du json consulter un fichier dans team_fixture

/* Ce fichier permet d'extraire tous les matchs des equipes de PL et Championship avec les bonnes infos
Les statistiques des matchs se trouvent dans stg_matchs_stats (jointure nécessaire) */


WITH fixtures_brut AS ( 
SELECT 
    unnest(response) AS match  {# aplatir la liste #}
FROM {{ ref("source_matchs")}} 
WHERE results > 0  {# Suppression des requetes avec erreur #}
),

fixtures_cleaned AS(

    SELECT 

        DISTINCT (match.fixture.id)::BIGINT AS fixture_id, -- matchs sont en doubles car on regarde tous les matchs d'une equipe 
        split_part((match.fixture.referee)::VARCHAR,',',1) AS  referee_fixture,
        to_timestamp((match.fixture.timestamp)::BIGINT) AS  date_fixture,
        (match.fixture.venue.name)::VARCHAR AS statdium_name,

        (match.league.id)::INT AS id_championnat,
        (match.league.name)::VARCHAR AS name_championnat,
        (match.league.season)::INT as season,


        (match.teams.home.id)::INT AS id_home_team,
        (match.teams.home.name)::VARCHAR AS home_team,
        (match.teams.home.winner)::VARCHAR is_home_winner,

        (match.teams.away.id)::INT AS id_away_team,
        (match.teams.away.name)::VARCHAR AS away_team,
        (match.teams.away.winner)::VARCHAR is_away_winner,

        (match.goals.home)::INT AS home_goal,
        (match.goals.away)::INT  AS away_goal,

        (match.score.penalty.home)::INT as home_penalty,
        (match.score.penalty.away)::INT as away_penalty


        FROM fixtures_brut

)

SELECT * from fixtures_cleaned