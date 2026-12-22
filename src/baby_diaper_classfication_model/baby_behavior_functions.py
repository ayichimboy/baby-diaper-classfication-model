import pandas as pd               
import numpy as np                 
from pathlib import Path
import logging
import sqlite3
import joblib

from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt 
import seaborn as sns    
from sklearn.preprocessing import LabelEncoder
from sklearn.base import clone
from xgboost import XGBClassifier
from sklearn.decomposition import PCA
from datetime import datetime

logging.basicConfig(
    level= logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y%m%d-%H%M%S"
)

from scipy.stats import randint, uniform, loguniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


today = datetime.today().strftime("%Y%m%d-%H%M%S")


# clean columns and data 
def _clean_columns(df:pd.DataFrame)->pd.DataFrame:
    df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")
    return df


def event_choice(df:pd.DataFrame, 
                 event:str="diaper_change", 
                 diaper_col:str="event_type")-> pd.DataFrame:
    birth_date = pd.Timestamp("2022-02-09")
    one_year_birthday = pd.Timestamp("2023-02-09")
    dfn = _clean_columns(df)
    dfn = dfn[dfn[diaper_col].eq(event)]
    dfn = dfn.loc[:, ["event_subtype"]]
    dfn = dfn[(dfn.index >= birth_date)&
              (dfn.index <= one_year_birthday)] 
    logging.info("Choice event Complete")
    return dfn


def create_features(df:pd.DataFrame)-> pd.DataFrame:
    if not isinstance(df, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce", format="mixed")
        
    if df.index.duplicated().any():
        df = df[~df.index.duplicated()]
        
    if df.index.hasnans:
        raise ValueError("Index Must be a DatetimeIndex")
    
    if df["event_subtype"].isna().any():
        raise ValueError("Expected Target has NA values")
    
    unique_diaper_events = ['Wet', 'Dry', 'Mixed', 'Dirty']
    event = df["event_subtype"].unique()
    missing = [col for col in unique_diaper_events 
               if col not in event] 
    if missing:
        raise ValueError("Missing Required Labels") 
    df["event_new"] = np.where(df["event_subtype"].eq("Wet"),
                               "wet_diaper",
                               "other_diaper") 
    df["previous_time"] = df.index.diff().total_seconds()/60
    df["feeding_time"] = df.index.hour

    hours = df.index.hour + df.index.minute/ 60
    angle = np.pi * 2 * (hours/24)
    df["hour_sin"] = np.sin(angle)
    df["hour_cos"] = np.cos(angle)
    birth_date = pd.Timestamp("2022-02-09")  
    df["baby_age_days"] = (df.index.normalize() - birth_date.normalize()).days
    lags = [2, 3, 5, 7]
    for lag in lags:
        df[f"lag_{lag}"] = df["previous_time"].rolling(lag, min_periods=1).mean()
         
    df["period"] = np.where(
    df["feeding_time"].between(6, 17),
    "day",
    "night"
                            )
    df["night"] = (df["period"] == "night").astype(int)
    df["day"] = (df["period"] == "day").astype(int)
    df = df.dropna()
    
    logging.info("All Features Created Successfully")
    return df


def split_data(df:pd.DataFrame, train_size=0.8)->tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    
    df = df.drop(columns=["period", "event_subtype"])
    
    if not 0 < train_size < 1:
        raise ValueError("train size must be between 0 and 1")
    
    unique_time = df.index.normalize().unique()
    split_idx = int(len(unique_time) * train_size)
    
    if split_idx == 0 or split_idx >= len(unique_time):
        raise ValueError("Insufficient dates for splitting")
    
    split = unique_time[split_idx]
    x_train = df.loc[df.index < split]
    x_test = df.loc[df.index >= split]
    
    X_train = x_train.drop(columns=["event_new"])
    X_test  = x_test.drop(columns=["event_new"])
    
    encoder = LabelEncoder()
    y_train = pd.Series(encoder.fit_transform(x_train["event_new"]),
                        index=X_train.index,
                        name="target")
    y_test  = pd.Series(encoder.fit_transform(x_test["event_new"]),
                                    index=X_test.index,
                                    name="target"
                                    )
    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("Target contains NA values")
    
    return X_train, X_test, y_train, y_test, encoder


def define_params()-> dict:

    models = {
        "XGBoost": XGBClassifier(
            objective="multi:softprob",
            num_class=4,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        ),
        "Random Forest": RandomForestClassifier(
            random_state=42,
            n_jobs=1
        )  
             }
    params = {
        "XGBoost": {
            "classifier__n_estimators": randint(100, 501),
            "classifier__max_depth": randint(2, 7),
            "classifier__learning_rate": loguniform(0.01, 0.3),
            "classifier__subsample": uniform(0.6, 0.4),
            "classifier__colsample_bytree": uniform(0.6, 0.4),
            "classifier__min_child_weight": randint(1, 11),
            "classifier__gamma": uniform(0, 3),
            "classifier__reg_alpha": loguniform(0.001, 10),
            "classifier__reg_lambda": loguniform(0.1, 20)
            },

        "Random Forest": {
            "classifier__n_estimators": randint(100, 501),
            "classifier__max_depth": [3, 5, 7, 10, 15, None],
            "classifier__min_samples_split": randint(2, 21),
            "classifier__min_samples_leaf": randint(1, 11),
            "classifier__max_features": ["sqrt", "log2", 0.5],
            "classifier__bootstrap": [True, False],
            "classifier__criterion": ["gini", "entropy"]
        }
    }

    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted"
    }
    return models, params, scoring

def main()->None:
    
    
if __name_=="__main__":
    main()