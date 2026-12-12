import pandas as pd
import numpy as np
import boto3
from dotenv import load_dotenv
import os
import joblib
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from data_science.feature_engineering import get_train_df




def model_training(training_df) :

    training_df = training_df.dropna()

    FEATURES = ['last_60_matchs_average_goal', 'diff_elo',
     'home_attack_goals_rolling', 'home_taken_goals_rolling',
       'home_attack_total_shots_rolling', 'home_taken_total_shots_rolling',
       'away_attack_goals_rolling',
       'away_taken_goals_rolling', 'away_attack_shots_on_rolling',
       'away_attack_total_shots_rolling',
       'away_taken_total_shots_rolling',
       'away_taken_shots_inbox_rolling',
       "home_offsides_conceded_rolling","home_total_passes_rolling",
       "away_offsides_conceded_rolling","away_total_passes_rolling",
       "is_late_season"
    ]
    TARGET  = "is_over_2.5"

    X_train = training_df[FEATURES]
    y_train = training_df[TARGET]

    pipeline = Pipeline(
        [
            ("scaler",StandardScaler()),
            ("model", LogisticRegression(C=0.05))
        ]
    )
    pipeline.fit(X_train,y_train)
    model_path = Path(__file__).resolve().parent / "logreg_over25.joblib"
    joblib.dump({"pipeline" : pipeline,"features" : FEATURES},model_path)



    """  Pour afficher les poids
    poids = pipeline["model"].coef_[0]
    print(pd.DataFrame( {"feature" : X_train.columns, "poids" : poids}).sort_values(by="poids",ascending=False))
    """





def main() : 
    training_df = get_train_df()
    model_training(training_df)



if __name__ == '__main__' : 
    main()






