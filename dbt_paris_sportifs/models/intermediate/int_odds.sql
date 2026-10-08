{{ config(
    materialized='external',
      location ='s3://api-football-710945770560-eu-west-3-an/silver/intermediate/' ~ this.name ~'.parquet'
    )}}


WITH odds AS(
    SELECT *
    FROM {{ref("stg_odds")}}
    WHERE date_match > '2016-05-17'  -- Filtre la saison 2015 car dans matchs nous ne l'avons pas
), 


-- csv dans seeds
mapping_team_odds AS (
    SELECT *
    FROM {{ ref("mapping_odds") }}
),

matchs AS (
    SELECT *
    FROM {{ ref("stg_matchs")}}
),

-- matching football uk and api-football team name.
mapped_team_odds AS(
SELECT 
    date_match,
    COALESCE(mto_home.team_id,NULL) AS id_home_team,
    COALESCE(mto_away.team_id,NULL) AS id_away_team,
    odds.pinnacle_over_2_5,
    odds.pinnacle_under_2_5
FROM odds 
LEFT JOIN mapping_team_odds mto_home
    ON odds.home_team = mto_home.odds_name
LEFT JOIN mapping_team_odds mto_away
    ON odds.away_team = mto_away.odds_name

),

-- Jointure sur matchs afin d'avoir les fixtures id avec les odds
joined_odds_fixture_id AS ( 
    SELECT
        m.fixture_id,
        mto.date_match,
        mto.id_home_team,
        mto.id_away_team,
        mto.pinnacle_over_2_5,
        mto.pinnacle_under_2_5,
    FROM mapped_team_odds mto
    LEFT JOIN matchs m
        ON  mto.date_match::DATE = m.date_fixture::DATE -- Initialement les dates ne sont pas au meme format.
        AND mto.id_home_team = m.id_home_team
        AND mto.id_away_team = m.id_away_team
)

SELECT *
FROM joined_odds_fixture_id 