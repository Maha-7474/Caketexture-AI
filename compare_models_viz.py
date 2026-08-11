"""
Desktop Model Comparison & Visualization Script.
Compares Accuracy & Weighted F1 across 4 specific models:
1. Decision Tree
2. XGBoost
3. Logistic Regression
4. Random Forest
Generates side-by-side comparative visualizations for Softness, Moisture, Sponginess, and Overall Quality.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

from src.utils import logger, ensure_directories

RANDOM_STATE = 42
TARGET_MODELS = {
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    'XGBoost': xgb.XGBClassifier(eval_metric='mlogloss', random_state=RANDOM_STATE),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
}

TARGETS = ['softness', 'moisture', 'sponginess', 'overall_quality']


def run_model_comparison_viz(base_dir: str):
    ensure_directories(base_dir)
    features_csv = os.path.join(base_dir, "data", "features.csv")
    
    if not os.path.exists(features_csv):
        from src.train import extract_dataset_features
        df_features = extract_dataset_features(base_dir)
    else:
        df_features = pd.read_csv(features_csv)
        
    non_feature_cols = ['sample_id', 'softness', 'moisture', 'sponginess', 'overall_quality']
    feature_names = [c for c in df_features.columns if c not in non_feature_cols]
    
    X = df_features[feature_names].values
    
    results_list = []
    
    for target in TARGETS:
        y = df_features[target].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        for name, model in TARGET_MODELS.items():
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
            
            results_list.append({
                'Target': target.replace('_', ' ').title(),
                'Model': name,
                'Accuracy': round(acc * 100, 2),
                'Weighted_F1': round(f1 * 100, 2)
            })
            
    df_res = pd.DataFrame(results_list)
    print("\n" + "="*70)
    print("       MODEL ACCURACY & F1 COMPARISON SUMMARY TABLE (%)")
    print("="*70)
    print(df_res.to_string(index=False))
    print("="*70 + "\n")
    
    # Generate Visualization Plot
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Cake Quality ML Model Accuracy Comparison\n(Decision Tree vs XGBoost vs Logistic Regression vs Random Forest)", fontsize=16, fontweight='bold')
    
    palette = {"Decision Tree": "#3B82F6", "XGBoost": "#10B981", "Logistic Regression": "#F59E0B", "Random Forest": "#8B5CF6"}
    
    targets_title = ['Softness', 'Moisture', 'Sponginess', 'Overall Quality']
    
    for idx, target_title in enumerate(targets_title):
        ax = axes[idx // 2, idx % 2]
        sub_df = df_res[df_res['Target'] == target_title]
        
        bars = sns.barplot(
            data=sub_df,
            x='Model',
            y='Accuracy',
            palette=palette,
            ax=ax,
            edgecolor='black'
        )
        
        ax.set_title(f"{target_title} Classification Accuracy", fontsize=13, fontweight='bold')
        ax.set_ylabel("Accuracy (%)", fontsize=11)
        ax.set_ylim(0, 115)
        ax.set_xlabel("")
        
        # Add values on top of bars
        for b in bars.patches:
            height = b.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(b.get_x() + b.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
                        
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)
    
    plot_path = os.path.join(base_dir, "results", "plots", "model_accuracy_comparison.png")
    plt.savefig(plot_path, dpi=300)
    print(f"[OK] Accuracy visualization chart saved to: {plot_path}")
    
    return df_res, plot_path


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.dirname(__file__))
    run_model_comparison_viz(base_dir)
