
import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from joblib import dump, load
import yaml
import os


def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def read_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def basic_clean(df: pd.DataFrame, target_col: str, id_cols: List[str]) -> pd.DataFrame:
    # Drop id columns if present
    for c in id_cols:
        if c in df.columns:
            df = df.drop(columns=[c])
    # Drop full duplicate rows
    df = df.drop_duplicates()
    # Handle missing values: numeric -> median, categorical -> mode
    for col in df.columns:
        if col == target_col:
            df[col] = df[col].astype(str)
            df[col] = df[col].fillna(df[col].mode().iloc[0])
        else:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0])
    return df


def cap_outliers_iqr(df: pd.DataFrame, feature_cols: List[str], whisker: float = 1.5) -> pd.DataFrame:
    dfc = df.copy()
    for col in feature_cols:
        if col not in dfc.columns:
            continue
        if not pd.api.types.is_numeric_dtype(dfc[col]):
            continue
        q1, q3 = dfc[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - whisker * iqr
        upper = q3 + whisker * iqr
        dfc[col] = dfc[col].clip(lower, upper)
    return dfc


def split_and_scale(df: pd.DataFrame, feature_cols: List[str], target_col: str, test_size: float, random_state: int):
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, stratify=y_enc, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, le, scaler
