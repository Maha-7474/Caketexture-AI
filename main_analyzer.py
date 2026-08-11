"""
Standalone Python Desktop Image Analyzer & Model Comparison Script.
Runs directly in Python (no web server required).

Usage:
  py -3 main_analyzer.py --image data/raw/sample_001.jpg
  py -3 main_analyzer.py  (Uses default sample image)
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add project directory to python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.utils import ensure_directories, QUALITY_LABEL_MAP, ATTRIBUTE_LABEL_MAP
from src.predict import CakeQualityPredictor
from compare_models_viz import run_model_comparison_viz


def analyze_cake_image(image_path: str, models_dir: str):
    """
    Load input image, extract GLCM/LBP/Color/Crumb features, and print quality predictions.
    """
    if not os.path.exists(image_path):
        print(f"❌ Error: Image file '{image_path}' not found!")
        return
        
    print("\n" + "="*75)
    print(f" CAKE QUALITY ASSESSMENT SYSTEM -- DESKTOP ANALYZER")
    print("="*75)
    print(f" Processing Input Image: {image_path}\n")
    
    predictor = CakeQualityPredictor(models_dir)
    results, processed_data = predictor.predict(image_path)
    
    print("-" * 75)
    print("  PREDICTED TEXTURE & QUALITY RESULTS:")
    print("-" * 75)
    
    soft = results['softness']['label']
    soft_p = results['softness']['probabilities']
    
    moist = results['moisture']['label']
    moist_p = results['moisture']['probabilities']
    
    spong = results['sponginess']['label']
    spong_p = results['sponginess']['probabilities']
    
    overall = results['overall_quality']['label']
    
    print(f"  * SOFTNESS         :  {soft:<12} (Confidence: {max(soft_p)*100:.1f}%)")
    print(f"  * MOISTURE         :  {moist:<12} (Confidence: {max(moist_p)*100:.1f}%)")
    print(f"  * SPONGINESS       :  {spong:<12} (Confidence: {max(spong_p)*100:.1f}%)")
    print(f"  * OVERALL QUALITY  :  {overall:<12}")
    print("-" * 75)
    
    print("\n SCIENTIFIC RATIONALE:")
    print(f"  {results['explanation']}\n")
    
    print("-" * 75)
    print("  KEY EXTRACTED COMPUTER VISION TEXTURE FEATURES:")
    print("-" * 75)
    feats = processed_data['features']
    key_features = [
        ('GLCM Contrast', feats.get('glcm_contrast', 0)),
        ('GLCM Homogeneity', feats.get('glcm_homogeneity', 0)),
        ('GLCM Energy', feats.get('glcm_energy', 0)),
        ('LBP Mean', feats.get('lbp_mean', 0)),
        ('LBP Variance', feats.get('lbp_variance', 0)),
        ('Porosity (%)', feats.get('porosity', 0) * 100),
        ('Pore Count', feats.get('pore_count', 0)),
        ('Avg Pore Size (px)', feats.get('avg_pore_size', 0)),
        ('Edge Density', feats.get('edge_density', 0))
    ]
    for k, v in key_features:
        print(f"  * {k:<25}: {v:.4f}")
    print("=" * 75 + "\n")
    
    # Save diagnostic visualization plot of Preprocessing + Prediction Breakdown
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle(f"Cake Quality Desktop Analysis Report\n[{os.path.basename(image_path)}]", fontsize=14, fontweight='bold')
    
    axes[0, 0].imshow(processed_data['processed_dict']['raw_image'])
    axes[0, 0].set_title("1. Raw Input Image")
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(processed_data['processed_dict']['roi_image'])
    axes[0, 1].set_title("2. Cropped Crumb ROI")
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(processed_data['diagnostic_maps']['pore_mask'], cmap='gray')
    axes[1, 0].set_title("3. Air Cell Pore Detection")
    axes[1, 0].axis('off')
    
    # Text summary panel
    axes[1, 1].axis('off')
    summary_text = (
        f"PREDICTION SUMMARY\n\n"
        f"Softness   : {soft}\n"
        f"Moisture   : {moist}\n"
        f"Sponginess : {spong}\n\n"
        f"OVERALL QUALITY:\n>> {overall} <<"
    )
    axes[1, 1].text(0.1, 0.3, summary_text, fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="#DCFCE7", edgecolor="#166534", lw=2))
    
    plt.tight_layout()
    report_plot = os.path.join(BASE_DIR, "results", "plots", "single_sample_report.png")
    plt.savefig(report_plot, dpi=300)
    print(f"Sample analysis report chart saved to: {report_plot}\n")


def main():
    parser = argparse.ArgumentParser(description="Standalone Cake Quality Image Analyzer & ML Model Comparison")
    parser.add_argument("--image", type=str, default=None, help="Path to input cake image (.jpg, .png)")
    args = parser.parse_args()
    
    ensure_directories(BASE_DIR)
    models_dir = os.path.join(BASE_DIR, "models")
    
    # Check if models exist, if not, train them
    if not os.path.exists(os.path.join(models_dir, "softness_model.pkl")):
        print("Training ML models on baseline dataset...")
        from src.generate_sample_data import generate_demo_dataset
        from src.train import train_and_evaluate_all_targets
        generate_demo_dataset(BASE_DIR, num_samples=30)
        train_and_evaluate_all_targets(BASE_DIR)
        
    # Step 1: Run Model Accuracy Comparison Visualization across Decision Tree, XGBoost, Logistic Regression, Random Forest
    print("\n[STEP 1/2] RUNNING MODEL COMPARISON VISUALIZATION...")
    run_model_comparison_viz(BASE_DIR)
    
    # Step 2: Analyze target image
    image_path = args.image
    if image_path is None:
        default_img = os.path.join(BASE_DIR, "data", "raw", "sample_001.jpg")
        if os.path.exists(default_img):
            image_path = default_img
        else:
            from src.generate_sample_data import generate_demo_dataset
            generate_demo_dataset(BASE_DIR, num_samples=30)
            image_path = os.path.join(BASE_DIR, "data", "raw", "sample_001.jpg")
            
    print(f"\n[STEP 2/2] ANALYZING CAKE IMAGE: '{image_path}'...")
    analyze_cake_image(image_path, models_dir)


if __name__ == "__main__":
    main()
