import re
import numpy as np
import pandas as pd
from typing import List, Tuple

# Columns typical to US Accidents dataset; adjust as needed
NUMERIC_WEATHER_COLS = [
    "Temperature(F)", "Humidity(%)", "Wind_Speed(mph)", "Visibility(mi)", "Pressure(in)"
]

BINARY_INFRA_COLS = [
    "Amenity","Bump","Crossing","Give_Way","Junction","No_Exit","Railway","Roundabout",
    "Station","Stop","Traffic_Calming","Traffic_Signal","Turning_Loop"
]

CATEGORICAL_COLS = [
    "Weather_Condition","Sunrise_Sunset","State"
]

DATETIME_COL = "Start_Time"
TEXT_ROAD_COLS = ["Street","Description"]

def _coerce_bools(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = df[c].astype(float).fillna(0.0)
        else:
            df[c] = 0.0
    return df

def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    return df

def _derive_time_parts(df: pd.DataFrame, dt_col: str) -> pd.DataFrame:
    if dt_col not in df.columns:
        raise ValueError(f"Expected datetime column '{dt_col}' not found.")
    dt = pd.to_datetime(df[dt_col], errors="coerce")
    df["hour"] = dt.dt.hour.fillna(0).astype(int)
    df["dayofweek"] = dt.dt.dayofweek.fillna(0).astype(int)
    df["month"] = dt.dt.month.fillna(0).astype(int)
    df["is_weekend"] = df["dayofweek"].isin([5,6]).astype(int)
    df["rush_hour"] = df["hour"].isin([7,8,9,16,17,18]).astype(int)
    return df

def _road_type_flags(df: pd.DataFrame, text_cols: List[str]) -> pd.DataFrame:
    text = (df[text_cols].astype(str).agg(" ".join, axis=1) if set(text_cols).issubset(df.columns)
            else pd.Series([""]*len(df)))
    s = text.str.lower()
    df["is_interstate"] = s.str.contains(r"\bi[- ]?\d{1,3}\b").astype(int)
    df["is_highway"] = s.str.contains(r"\b(hwy|highway|state route|sr-)\b").astype(int)
    df["is_rural"] = s.str.contains(r"\b(rural|farm|county road|cr-)\b").astype(int)
    df["is_city_street"] = s.str.contains(r"\b(st|street|ave|avenue|blvd|road|rd)\b").astype(int)
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = _coerce_bools(df, BINARY_INFRA_COLS)
    df = _coerce_numeric(df, NUMERIC_WEATHER_COLS)
    df = _derive_time_parts(df, DATETIME_COL)
    df = _road_type_flags(df, [c for c in TEXT_ROAD_COLS if c in df.columns])
    # Normalize Sunrise_Sunset variants
    if "Sunrise_Sunset" in df.columns:
        df["Sunrise_Sunset"] = df["Sunrise_Sunset"].replace({"Nighttime":"Night","Daytime":"Day"})
    return df

def select_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    keep = (
        NUMERIC_WEATHER_COLS +
        BINARY_INFRA_COLS +
        ["hour","dayofweek","month","is_weekend","rush_hour",
         "is_interstate","is_highway","is_rural","is_city_street"] +
        CATEGORICAL_COLS
    )
    exist = [c for c in keep if c in df.columns]
    return df[exist], exist

def prepare_target(df: pd.DataFrame, target_col: str):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
    return df[target_col]
