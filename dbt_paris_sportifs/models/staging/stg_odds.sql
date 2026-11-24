{{ config(materialized ='view')}}



WITH odds_bruts AS (
    SELECT *
    FROM  {{ref("source_odds")}}
),

parsed_dates AS (
    SELECT 
        -- Certains Date ne passent pas avec duckdb read_csv donc dans le profil on lit en VARCHAR puis on transforme en date
       COALESCE(
            TRY_STRPTIME(CAST(Date AS VARCHAR), '%d/%m/%Y'), -- Format complet ex: 25/12/2023
            TRY_STRPTIME(CAST(Date AS VARCHAR), '%d/%m/%y')  -- Format abrégé ex: 25/12/23
        ) AS raw_date,
        HomeTeam AS home_team,
        AwayTeam AS away_team,
        COALESCE("P>2.5", "BbMx>2.5","Max>2.5") AS pinnacle_over_2_5,  -- coalesce nécessaire car pinnacle données manquantes
        COALESCE("P<2.5", "BbMx<2.5","Max<2.5") AS pinnacle_under_2_5,
    FROM odds_bruts
),

odds AS (
    SELECT 
        -- Si l'année est < 100 (ex: 0016), on lui ajoute 2000 ans
        CASE
          WHEN EXTRACT (YEAR FROM raw_date) < 100
          THEN raw_date + INTERVAL 2000 YEAR
          ELSE raw_date 
        END AS date_match,
        home_team,
        away_team,
        pinnacle_over_2_5,
        pinnacle_under_2_5
    FROM parsed_dates
)


SELECT *
FROM odds








