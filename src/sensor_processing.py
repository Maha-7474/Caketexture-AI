"""
Sensor Processing & Feature Fusion Module.
Supports optional lab physical measurement inputs (moisture_value, hardness_value, compression_value, elasticity_value)
and integrates them with computer vision image features.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple, Any
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger("CakeQualityAssessment.SensorProcessing")

SENSOR_COLUMNS = [
    'moisture_value',
    'hardness_value',
    'compression_value',
    'elasticity_value'
]


def load_sensor_data(sensor_csv_path: str) -> Optional[pd.DataFrame]:
    """
    Load optional sensor data CSV file. Returns None if file does not exist.
    """
    if not os.path.exists(sensor_csv_path):
        logger.info(f"Sensor CSV file not found at '{sensor_csv_path}'. Running in Image-Only Mode.")
        return None
    try:
        df = pd.read_csv(sensor_csv_path)
        logger.info(f"Loaded sensor dataset with {len(df)} samples.")
        return df
    except Exception as e:
        logger.error(f"Error loading sensor CSV: {e}")
        return None


def preprocess_sensor_dataframe(
    df: pd.DataFrame,
    imputer: Optional[SimpleImputer] = None,
    fit: bool = True
) -> Tuple[pd.DataFrame, SimpleImputer]:
    """
    Preprocess sensor dataframe with median missing-value imputation and outlier clipping.
    """
    df_clean = df.copy()
    sensor_cols = [col for col in SENSOR_COLUMNS if col in df_clean.columns]
    
    if not sensor_cols:
        return df_clean, imputer or SimpleImputer(strategy='median')
        
    if fit or imputer is None:
        imputer = SimpleImputer(strategy='median')
        df_clean[sensor_cols] = imputer.fit_transform(df_clean[sensor_cols])
    else:
        df_clean[sensor_cols] = imputer.transform(df_clean[sensor_cols])
        
    # Clip extreme statistical outliers (beyond 4 std dev)
    for col in sensor_cols:
        mean_val = df_clean[col].mean()
        std_val = df_clean[col].std()
        if std_val > 0:
            df_clean[col] = np.clip(df_clean[col], mean_val - 4*std_val, mean_val + 4*std_val)
            
    return df_clean, imputer


def combine_features(
    image_features_df: pd.DataFrame,
    sensor_df: Optional[pd.DataFrame] = None
) -> Tuple[pd.DataFrame, bool]:
    """
    Combine image features and optional sensor features.
    
    Returns:
        combined_df (pd.DataFrame): Merged feature matrix.
        sensor_enabled (bool): Flag indicating whether sensor features are active.
    """
    if sensor_df is None or sensor_df.empty or 'sample_id' not in sensor_df.columns:
        logger.info("Sensor data omitted or unavailable. Returning image-only features.")
        return image_features_df, False
        
    # Merge on sample_id
    combined = pd.merge(image_features_df, sensor_df, on='sample_id', how='left')
    
    # Check if sensor columns are present
    available_sensor_cols = [c for c in SENSOR_COLUMNS if c in combined.columns]
    if not available_sensor_cols:
        return image_features_df, False
        
    # Impute missing sensor values if any sample lacked sensor readings
    imputer = SimpleImputer(strategy='median')
    combined[available_sensor_cols] = imputer.fit_transform(combined[available_sensor_cols])
    
    logger.info(f"Successfully combined image features with {len(available_sensor_cols)} sensor attributes.")
    return combined, True
