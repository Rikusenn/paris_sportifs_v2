
WITH matchs_brut AS ( 
SELECT 
   *
FROM {{ ref("source_matchs")}} 
)

SELECT * from matchs_brut