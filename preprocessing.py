# preprocessing.py — Feature engineering pipeline
# encoding: utf-8

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings

# ----------------------------------------------------------
# RAW COLUMNS
# ----------------------------------------------------------
LEGACY_COLS = ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion"]

ENRICHED_COLS = [
    "StudyTimePerDay", "LoginDaysPerWeek", "HomeworksOnTime",
    "PrefVideo", "PrefText", "PrefPractice",
    "SelfMotivation", "Autonomy"
]

RAW_COLS = LEGACY_COLS + ENRICHED_COLS

# Default median imputations
_DEFAULTS = {
    "StudyTimePerDay": 2.0,
    "LoginDaysPerWeek": 3.0,
    "HomeworksOnTime": 65.0,
    "PrefVideo": 50.0,
    "PrefText": 50.0,
    "PrefPractice": 50.0,
    "SelfMotivation": 55.0,
    "Autonomy": 50.0,
}

# ----------------------------------------------------------
# FINAL FEATURE VECTOR
# ----------------------------------------------------------
FEATURE_COLS = [
    "engagement_norm",
    "participation_norm",
    "content_norm",
    "ratio_interactif",
    "diversite",
    "stabilite",
    "lecture_passive",
    "motivation",
    "studytime_norm",
    "login_regular",
    "homework_punctuality",
    "motivation_self",
    "autonomy",
    "preference_agile",
]

# ----------------------------------------------------------
# LOADING
# ----------------------------------------------------------
def load_data(path="data/xAPI-Edu-Data.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Placez le dataset dans data/"
        )

    df = pd.read_csv(path)

    # Validate required columns
    missing = [c for c in LEGACY_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    # Impute enriched cols if missing
    for col in ENRICHED_COLS:
        if col not in df.columns:
            df[col] = _DEFAULTS[col]
            warnings.warn(f"Colonne {col} imputée par défaut {df[col]}.")

    # Clean
    df = df.dropna(subset=LEGACY_COLS)
    df[RAW_COLS] = df[RAW_COLS].clip(lower=0)

    return df

# ----------------------------------------------------------
# FEATURE ENGINEERING
# ----------------------------------------------------------
def create_features(df):
    df = df.copy()
    eps = 1e-6

    # Guarantee enriched columns exist (for transform_single)
    for col, default in _DEFAULTS.items():
        if col not in df.columns:
            df[col] = default

    rh = df["raisedhands"].astype(float)
    vr = df["VisITedResources"].astype(float)
    av = df["AnnouncementsView"].astype(float)
    dis = df["Discussion"].astype(float)

    df["engagement_norm"] = (rh + vr + av + dis) / 400
    df["participation_norm"] = (rh + dis) / 200
    df["content_norm"] = (vr + av) / 200
    df["ratio_interactif"] = (rh + dis) / (rh + vr + av + dis + eps)

    def shannon(row):
        arr = np.array([
            row["raisedhands"], row["VisITedResources"],
            row["AnnouncementsView"], row["Discussion"]
        ], dtype=float)
        arr = arr / (arr.sum() + eps)
        arr = arr[arr > 0]
        return -np.sum(arr * np.log2(arr)) / 2.0

    df["diversite"] = df.apply(shannon, axis=1)

    raw_matrix = df[RAW_COLS].astype(float).values
    mean = raw_matrix.mean(axis=1) + eps
    std = raw_matrix.std(axis=1)
    df["stabilite"] = 1.0 / (1.0 + std / mean)

    df["lecture_passive"] = (av + vr * 0.5) / 150
    df["motivation"] = (rh * 0.35 + dis * 0.30 + vr * 0.20 + av * 0.15) / 100

    df["studytime_norm"] = df["StudyTimePerDay"] / 10
    df["login_regular"] = df["LoginDaysPerWeek"] / 7
    df["homework_punctuality"] = df["HomeworksOnTime"] / 100

    df["motivation_self"] = df["SelfMotivation"] / 100
    df["autonomy"] = df["Autonomy"] / 100

    df["preference_agile"] = (
        df["PrefVideo"] + df["PrefText"] + df["PrefPractice"]
    ) / 300

    df[FEATURE_COLS] = df[FEATURE_COLS].clip(0, 1)
    return df

# ----------------------------------------------------------
# SCALING
# ----------------------------------------------------------
def prepare_data(df, path="models/scaler.pkl"):
    X = df[FEATURE_COLS].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, path)
    return Xs, scaler

# ----------------------------------------------------------
# SINGLE SAMPLE
# ----------------------------------------------------------
def transform_single(student_dict, scaler):
    row = pd.DataFrame([student_dict])
    row = create_features(row)
    X = row.reindex(columns=FEATURE_COLS, fill_value=0).values

    if X.shape[1] != scaler.n_features_in_:
        raise ValueError("Incompatibilité de dimensions. Retrain nécessaire.")

    return scaler.transform(X)