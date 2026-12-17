import dagster as dg



# Tout le reste pour avoir les preds sans train
daily_job =   dg.define_asset_job(
    name="daily_job",
    selection = dg.AssetSelection.all() - dg.AssetSelection.assets("train_model_asset"),
    
    )


# un job pour le train
train_model_job = dg.define_asset_job(
    name = "train_model_job",
    selection = ["train_model_asset"],
)




