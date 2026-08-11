"""
Dataset Generation Utility for Synthetic Demo Testing & Pipeline Verification.
Creates realistic procedural cake crumb images and metadata marked as SYNTHETIC
to enable out-of-the-box demonstration of the pipeline without violating research ethics.
"""

import os
import cv2
import numpy as np
import pandas as pd
import logging
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import ensure_directories

logger = logging.getLogger("CakeQualityAssessment.DataGenerator")


def generate_synthetic_crumb_image(
    softness_level: int,
    moisture_level: int,
    sponginess_level: int,
    img_size: int = 512
) -> np.ndarray:
    """
    Generate a procedural synthetic cake crumb texture image matching given texture parameters.
    - Softness (0=Hard, 1=Medium, 2=Soft) affects base color brightness and smoothness.
    - Moisture (0=Dry, 1=Normal, 2=Moist) affects color saturation and darkness.
    - Sponginess (0=Dense, 1=Moderate, 2=Spongy) affects pore size and porosity density.
    """
    np.random.seed(softness_level * 100 + moisture_level * 10 + sponginess_level + 42)
    
    # Base background cake color (RGB)
    base_r = 220 - (moisture_level * 25) + (softness_level * 10)
    base_g = 190 - (moisture_level * 20) + (softness_level * 5)
    base_b = 130 - (moisture_level * 15)
    
    canvas = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    canvas[:, :, 0] = np.clip(base_r + np.random.normal(0, 10, (img_size, img_size)), 0, 255)
    canvas[:, :, 1] = np.clip(base_g + np.random.normal(0, 10, (img_size, img_size)), 0, 255)
    canvas[:, :, 2] = np.clip(base_b + np.random.normal(0, 10, (img_size, img_size)), 0, 255)
    
    # Generate air cell pore distributions (Sponginess determines pore frequency and size)
    num_pores = 150 + (sponginess_level * 250) + (softness_level * 100)
    min_radius = 2 + (sponginess_level * 2)
    max_radius = 6 + (sponginess_level * 5)
    
    for _ in range(num_pores):
        cx = np.random.randint(20, img_size - 20)
        cy = np.random.randint(20, img_size - 20)
        r = np.random.randint(min_radius, max_radius)
        
        # Pore color (shadowed interior air pocket)
        shadow_r = int(base_r * 0.4)
        shadow_g = int(base_g * 0.4)
        shadow_b = int(base_b * 0.4)
        
        cv2.circle(canvas, (cx, cy), r, (shadow_r, shadow_g, shadow_b), -1)
        
    # Apply Gaussian smoothing to blend pores into crumb matrix
    blurred = cv2.GaussianBlur(canvas, (3, 3), 0)
    return blurred


def generate_demo_dataset(base_dir: str, num_samples: int = 30) -> None:
    """
    Generate synthetic raw images, labels.csv, and sensor_data.csv for initial pipeline verification.
    """
    ensure_directories(base_dir)
    raw_dir = os.path.join(base_dir, "data", "raw")
    labels_file = os.path.join(base_dir, "data", "labels.csv")
    sensor_file = os.path.join(base_dir, "data", "sensor_data.csv")
    
    labels_list = []
    sensor_list = []
    
    logger.info(f"Generating {num_samples} synthetic cake samples for testing...")
    
    np.random.seed(42)
    for i in range(1, num_samples + 1):
        sample_id = f"sample_{i:03d}"
        
        # Assign attributes (0, 1, 2)
        softness = int(np.random.choice([0, 1, 2], p=[0.3, 0.4, 0.3]))
        moisture = int(np.random.choice([0, 1, 2], p=[0.3, 0.4, 0.3]))
        sponginess = int(np.random.choice([0, 1, 2], p=[0.3, 0.4, 0.3]))
        
        # Overall quality formula
        score = 0.35 * softness + 0.35 * moisture + 0.30 * sponginess
        if score < 0.8:
            overall = 0  # Poor
        elif score < 1.6:
            overall = 1  # Average
        else:
            overall = 2  # Good
            
        # Create image
        img = generate_synthetic_crumb_image(softness, moisture, sponginess)
        rel_img_path = os.path.join("data", "raw", f"{sample_id}.jpg")
        abs_img_path = os.path.join(base_dir, rel_img_path)
        
        cv2.imwrite(abs_img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Ground truth label record
        labels_list.append({
            'sample_id': sample_id,
            'image_path': rel_img_path.replace("\\", "/"),
            'softness': softness,
            'moisture': moisture,
            'sponginess': sponginess,
            'overall_quality': overall,
            'is_synthetic': True
        })
        
        # Optional sensor measurement record (correlated with ground truth)
        moisture_val = 15.0 + moisture * 8.0 + float(np.random.normal(0, 1.5))
        hardness_val = 25.0 - softness * 8.0 + float(np.random.normal(0, 1.2))
        compression_val = 40.0 + sponginess * 15.0 + float(np.random.normal(0, 2.0))
        elasticity_val = 0.5 + sponginess * 0.2 + float(np.random.normal(0, 0.03))
        
        sensor_list.append({
            'sample_id': sample_id,
            'moisture_value': round(max(5.0, moisture_val), 2),
            'hardness_value': round(max(2.0, hardness_val), 2),
            'compression_value': round(max(10.0, compression_val), 2),
            'elasticity_value': round(max(0.1, elasticity_val), 3)
        })
        
    df_labels = pd.DataFrame(labels_list)
    df_labels.to_csv(labels_file, index=False)
    
    df_sensor = pd.DataFrame(sensor_list)
    df_sensor.to_csv(sensor_file, index=False)
    
    logger.info(f"Synthetic demo dataset generated successfully at '{base_dir}/data/'.")


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    generate_demo_dataset(base_dir)
