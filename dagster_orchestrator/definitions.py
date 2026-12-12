from dagster import Definitions, load_assets_from_modules

from dagster_orchestrator import assets  # noqa: TID252
from dagster_dbt import DbtCliResource
from dagster_orchestrator.jobs import daily_job, train_model_job
from dagster_orchestrator.schedules import daily_schedule,train_model_schedule

all_assets = load_assets_from_modules([assets])

defs = Definitions(
    assets=all_assets,
    resources = {
        "dbt" : DbtCliResource(project_dir = assets.dbt_project)
    },
    jobs = [daily_job,train_model_job],
    schedules= [daily_schedule,train_model_schedule]
)



