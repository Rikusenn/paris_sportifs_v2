{# Pour le format du json consulter un fichier dans team_fixture#}


{{ config(materialized='view') }}


WITH fixtures_brut AS ( 
SELECT 
    unnest(response) AS match  {# aplatir la liste #}
FROM {{ ref("source_matchs")}} 
WHERE results > 0
),

fixtures_cleaned AS(

    SELECT 

        (match.fixture.id)::BIGINT AS id_fixture,
        (match.fixture.referee)::VARCHAR AS  referee_fixture,
        (match.fixture.timestamp)::BIGINT AS  date_fixture,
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