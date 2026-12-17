{{ config(
    materialized='external',
    location =  's3://api-football-710945770560-eu-west-3-an/silver/staging/' ~ this.name ~'.parquet'
    )
 }}



 WITH upcomming_matchs_bruts AS (
    SELECT *
    FROM {{ ref("source_upcomming_matchs") }}
 ),

upcomming_match_json AS (
 SELECT unnest(response) as data
 FROM upcomming_matchs_bruts
),

upcommig_matchs_cleaned AS(
SELECT 
    data.fixture.id as fixture_id,
    data.fixture.date as fixture_date,
    data.league.id as league_id,
    data.teams.home.id as home_id,
    data.teams.home.name as home_team,
    data.teams.away.id as away_id,
    data.teams.away.name as away_team

FROM upcomming_match_json
)

 
SELECT * FROM upcommig_matchs_cleaned