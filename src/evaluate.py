"""
Model Evaluation and Benchmarking Module.
Computes Accuracy, Precision, Recall, Weighted & Macro F1-Scores, Confusion Matrices,
Generates model performance comparison leaderboard table, and Feature Importance charts.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.train import get_candidate_models, TARGETS, RANDOM_STATE
from src.utils import logger, ensure_directories


def evaluate_and_generate_reports(base_dir: str) -> pd.DataFrame:
    """
    Evaluates candidate ML models on test set, generates confusion matrix visual artifacts,
    creates feature importance plots, and exports results/model_comparison.csv.
    """
    ensure_directories(base_dir)
    features_csv = os.path.join(base_dir, "data", "features.csv")
    
    if not os.path.exists(features_csv):
        raise FileNotFoundError("features.csv not found. Please run training pipeline first.")
        
    df_features = pd.read_csv(features_csv)
    non_feature_cols = ['sample_id', 'softness', 'moisture', 'sponginess', 'overall_quality']
    feature_names = [c for c in df_features.columns if c not in non_feature_cols]
    
    X = df_features[feature_names].values
    
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    else:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
    records = []
    
    sns.set_theme(style="whitegrid")
    
    for target in TARGETS:
        y = df_features[target].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        candidates = get_candidate_models()
        
        for model_name, model in candidates.items():
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            
            acc = accuracy_score(y_test, preds)
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
            macro_f1 = precision_recall_fscore_support(y_test, preds, average='macro', zero_division=0)[2]
            
            records.append({
                'Target': target.capitalize(),
                'Model': model_name,
                'Accuracy': round(acc, 4),
                'Precision': round(prec, 4),
                'Recall': round(rec, 4),
                'Weighted_F1': round(f1, 4),
                'Macro_F1': round(macro_f1, 4)
            })
            
            # Save confusion matrix plot for each target & model
            cm = confusion_matrix(y_test, preds)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
            ax.set_title(f"Confusion Matrix: {target.upper()} ({model_name})")
            ax.set_xlabel("Predicted Class")
            ax.set_ylabel("True Class")
            plt.tight_layout()
            
            cm_filename = f"cm_{target}_{model_name.replace(' ', '_').lower()}.png"
            cm_save_path = os.path.join(base_dir, "results", "confusion_matrices", cm_filename)
            plt.savefig(cm_save_path)
            plt.close()
            
    df_results = pd.DataFrame(records)
    csv_out = os.path.join(base_dir, "results", "model_comparison.csv")
    df_results.to_csv(csv_out, index=False)
    logger.info(f"Model comparison metrics saved to '{csv_out}'.")
    
    # Feature Importance Plot for Random Forest on Overall Quality
    y_overall = df_features['overall_quality'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y_overall, test_size=0.2, random_state=RANDOM_STATE, stratify=y_overall)
    X_train_scaled = scaler.transform(X_train)
    
    rf = candidates['Random Forest']
    rf.fit(X_train_scaled, y_train)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:15]  # Top 15 features
    
    plt.figure(figsize=(10, 6))
    plt.title("Top 15 Image & Texture Feature Importances (Random Forest)", fontsize=14)
    plt.barh(range(len(indices)), importances[indices][::-1], align='center', color='teal')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices[::-1]])
    plt.xlabel("Predictive Contribution / Relative Importance")
    plt.tight_layout()
    
    fi_plot_path = os.path.join(base_dir, "results", "plots", "feature_importance.png")
    plt.savefig(fi_plot_path)
    plt.close()
    logger.info(f"Feature importance visualization saved to '{fi_plot_path}'.")
    
    return df_results


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    evaluate_and_generate_reports(base_dir)
