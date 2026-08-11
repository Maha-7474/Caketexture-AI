"""
Machine Learning Training Pipeline Module.
Performs feature extraction across the dataset, exports features.csv, trains multiple
classifiers (Logistic Regression, KNN, Decision Tree, Random Forest, SVM, XGBoost),
selects the best model per target (Softness, Moisture, Sponginess, Overall Quality),
and saves trained models and scalers.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
from sklearn.metrics import f1_score, accuracy_score

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import preprocess_image
from src.feature_extraction import extract_all_features
from src.sensor_processing import load_sensor_data, combine_features
from src.utils import logger, ensure_directories

RANDOM_STATE = 42

TARGETS = ['softness', 'moisture', 'sponginess', 'overall_quality']


def extract_dataset_features(base_dir: str, use_sensor: bool = True) -> pd.DataFrame:
    """
    Load raw images and labels.csv, extract all computer vision features,
    combine with optional sensor data, and save features.csv.
    """
    labels_path = os.path.join(base_dir, "data", "labels.csv")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels file missing at '{labels_path}'. Run data generation or provide labels.csv.")
        
    df_labels = pd.read_csv(labels_path)
    feature_rows = []
    
    logger.info(f"Extracting texture features for {len(df_labels)} cake samples...")
    for idx, row in df_labels.iterrows():
        sample_id = row['sample_id']
        img_rel_path = row['image_path']
        img_abs_path = os.path.join(base_dir, img_rel_path)
        
        try:
            processed_dict = preprocess_image(img_abs_path)
            feats, _ = extract_all_features(processed_dict)
            feats['sample_id'] = sample_id
            feature_rows.append(feats)
        except Exception as e:
            logger.error(f"Failed feature extraction for sample '{sample_id}': {e}")
            
    df_features = pd.DataFrame(feature_rows)
    
    # Merge with target labels
    df_merged = pd.merge(df_features, df_labels[['sample_id', 'softness', 'moisture', 'sponginess', 'overall_quality']], on='sample_id')
    
    # Optional sensor integration
    if use_sensor:
        sensor_path = os.path.join(base_dir, "data", "sensor_data.csv")
        df_sensor = load_sensor_data(sensor_path)
        if df_sensor is not None:
            df_merged, _ = combine_features(df_merged, df_sensor)
            
    out_features_csv = os.path.join(base_dir, "data", "features.csv")
    df_merged.to_csv(out_features_csv, index=False)
    logger.info(f"Extracted feature dataset saved to '{out_features_csv}'. Total features: {df_merged.shape[1] - 5}")
    
    return df_merged


def get_candidate_models(random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    """
    Instantiate candidate machine learning classifiers.
    """
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=3),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
        'Support Vector Machine': SVC(probability=True, kernel='rbf', random_state=random_state),
        'XGBoost': xgb.XGBClassifier(eval_metric='mlogloss', random_state=random_state)
    }


def train_and_evaluate_all_targets(
    base_dir: str
) -> Tuple[Dict[str, Any], Dict[str, float], List[str]]:
    """
    Train multiple ML models on features.csv and select the best model per target attribute.
    """
    ensure_directories(base_dir)
    features_csv = os.path.join(base_dir, "data", "features.csv")
    
    if not os.path.exists(features_csv):
        df_features = extract_dataset_features(base_dir)
    else:
        df_features = pd.read_csv(features_csv)
        
    non_feature_cols = ['sample_id', 'softness', 'moisture', 'sponginess', 'overall_quality']
    feature_names = [c for c in df_features.columns if c not in non_feature_cols]
    
    X = df_features[feature_names].values
    
    best_models = {}
    evaluation_summary = {}
    
    # Save Feature Configuration
    feature_config = {
        'feature_names': feature_names,
        'num_features': len(feature_names)
    }
    joblib.dump(feature_config, os.path.join(base_dir, "models", "feature_config.pkl"))
    
    for target in TARGETS:
        y = df_features[target].values
        
        # Stratified 80/20 train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        # Fit scaler on training set to prevent data leakage
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Save scaler (using the one fitted on the dataset)
        joblib.dump(scaler, os.path.join(base_dir, "models", "scaler.pkl"))
        
        candidates = get_candidate_models()
        best_target_model = None
        best_target_name = ""
        best_f1 = -1.0
        
        logger.info(f"\n--- Training Models for Target: '{target.upper()}' ---")
        for model_name, model in candidates.items():
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average='weighted')
            
            logger.info(f"Model: {model_name:<22} | Acc: {acc:.4f} | Weighted F1: {f1:.4f}")
            evaluation_summary[f"{target}_{model_name}_f1"] = f1
            
            if f1 > best_f1:
                best_f1 = f1
                best_target_model = model
                best_target_name = model_name
                
        logger.info(f"Selected Best Model for '{target}': {best_target_name} (F1: {best_f1:.4f})")
        best_models[target] = (best_target_model, best_target_name)
        
        # Save individual target model
        model_save_path = os.path.join(base_dir, "models", f"{target}_model.pkl")
        joblib.dump(best_target_model, model_save_path)
        
    logger.info("\nAll target models successfully trained and saved to 'models/'.")
    return best_models, evaluation_summary, feature_names


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    train_and_evaluate_all_targets(base_dir)
