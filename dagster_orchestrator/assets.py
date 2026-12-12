from pathlib import Path
import dagster as dg
from dagster_dbt import DbtCliResource, DbtProject, dbt_assets
from data_extraction.get_matchs_stats import main as run_get_matchs_stats
from data_extraction.extract_upcoming_matchs import main as run_extract_upcomming_match
from data_transformation.elo_calculator import main as run_elo_calculator
from data_science.get_prediction_upcomming import main as run_prediction_upcomming
from data_science.train_model import main as run_train_model




DBT_PROJECT_DIR = Path(__file__).resolve().parent.parent / "dbt_paris_sportifs"


dbt_project = DbtProject(project_dir = DBT_PROJECT_DIR)
dbt_project.prepare_if_dev() # génération de manifest.json qui charge les fichiers dbtdans dagster


@dbt_assets(manifest=dbt_project.manifest_path)
def dbt_paris_sportifs_assets(context : dg.AssetExecutionContext, dbt : DbtCliResource) :
    # run = dbt run, build = dbt build
    yield from dbt.cli(["build"],context=context).stream()




@dg.multi_asset(
        specs = [
            dg.AssetSpec(key = dg.AssetKey(["donnees_s3","matchs_bruts"])),
            dg.AssetSpec(key = dg.AssetKey(["donnees_s3","matchs_stats_bruts"])),
            ]
        )
def get_matchs_stats_asset( context : dg.AssetExecutionContext) : 
    """ API request to api-football to get football data """
    context.log.info("Extract past football games history ")
    run_get_matchs_stats()





@dg.asset(deps = ["stg_matchs"],key = dg.AssetKey(["donnees_s3","elo_per_match_bruts"]))
def elo_calculator_asset(context : dg.AssetExecutionContext) :
    """  Calculate top 5 + seconde division teams elo.  """
    context.log.info(" Calculate top 5 + seconde division teams elo.")
    run_elo_calculator()

@dg.asset(deps =["int_matchs","int_elo_per_match"])
def train_model_asset(context : dg.AssetExecutionContext) :
    """ model logreg, le faire au moins une fois avant le début de chaque saison """
    context.log.info("Train logreg model over 2.5")
    run_train_model()



@dg.asset(key = dg.AssetKey(["donnees_s3","upcomming_matchs_bruts"]))
def extract_upcomming_matchs_asset(context : dg.AssetExecutionContext) : 
    """ Requete API afin d'extraire les prochains matchs sur les 7 prochains jours"""
    context.log.info("Extract upcomming match form api-football")
    run_extract_upcomming_match()


@dg.asset(deps = ["stg_upcomming_matchs","int_elo_per_match","int_matchs","train_model_asset"])  # Pas besoin de train train_model_asset tous les jours
def  get_prediction_upcomming_asset(context : dg.AssetExecutionContext) :
    """ Predit et donnes les cotes à jouer pour les matchs des 7 prochains jours"""
    context.log.info("Predict upcomming matchs 2.5 over")
    run_prediction_upcomming()





