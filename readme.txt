Source (à compléter) 

---> https://v3.football.api-sports.io/teams?league=39&season=2027  pour récuperer les id des équipes qui jouent dans la PL pour une saison donnée


Récupérer les odds : https://football-data.co.uk/ de pas mal de championnats. Attention mapping a réaliser. csv de mapping des noms d'équipes odds --> api football dans la partie seed de dbt.

L'elo est calculé par moi meme sur les 5 grands championnats et les 2eme ligues associées. Les matchs des autres championnats (europe,coupe...) ne sont pas pris en compte.
l'elo initial (2016) a été estimé par Claude. Puis cet elo evolue en fonction des matchs et de la formule que j'ai utilisé.


Workflow 

- (PS : je crois qu'il y a pas besoin, à vérifier) Récupérer les equipes qui jouent dans les 5 grands championnats + la 2eme division.
- Récupération data bruts matchs (matchs, matchs_stats) grace a api-football (api payante). Lancer le script data_extraction/get_matchs_stats2.py
- dbt run -s stg_matchs stg_matchs_stats : récuperer les infos sous forme de table propres et stocké en local db
- dbt run -s +int_matchs
- python elo_calculator.py. Attention, elo_calculator depend de stg_matchs qui envoie les données sur AWS avant d'etre recupéré par le script python afin de calculer les elos avant le debut du match.
- dbt run -s +int_elo_per_match. Charger dans dbt et l'upload sur AWS correctement.
- Upload les fichiers des cotes (odds) en téléchargeant les csv depuis football uk pour les 5 grands championnats.
- Mettre a jour si nécessaire le fichier de mapping dans Seed (perso j'ai utilisé Claude pour le mapping)
- Si le fichier de mapping a éte maj --> dbt seed --full-refresh.
- dbt run -s +int_odds. Pour ajouter a AWS la table des odds dans le bon format.

