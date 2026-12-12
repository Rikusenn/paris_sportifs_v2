import dagster as dg
from dagster_orchestrator.jobs import daily_job, train_model_job


daily_schedule = dg.ScheduleDefinition(
    job = daily_job,
    cron_schedule = "0 12 * * *",
    execution_timezone = "Europe/Paris",
)


train_model_schedule = dg.ScheduleDefinition(
    job = train_model_job,
    cron_schedule = "0 11 1 */3 *",
    execution_timezone = 'Europe/Paris',
)






