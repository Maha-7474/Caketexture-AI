"""
Inference Pipeline Module.
Loads trained Joblib models, feature config, and scaler to predict Softness, Moisture,
Sponginess, and Overall Quality from new cake crumb images and optional sensor inputs.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple

from src.preprocessing import preprocess_image
from src.feature_extraction import extract_all_features
from src.utils import QUALITY_LABEL_MAP, ATTRIBUTE_LABEL_MAP, logger

class CakeQualityPredictor:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.models = {}
        self.scaler = None
        self.feature_config = None
        self._load_artifacts()
        
    def _load_artifacts(self):
        """Load trained model weights, feature ordering config, and standard scaler."""
        config_path = os.path.join(self.models_dir, "feature_config.pkl")
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        
        if not os.path.exists(config_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError("Model artifacts not found. Please train models first using src/train.py.")
            
        self.feature_config = joblib.load(config_path)
        self.scaler = joblib.load(scaler_path)
        
        targets = ['softness', 'moisture', 'sponginess', 'overall_quality']
        for target in targets:
            m_path = os.path.join(self.models_dir, f"{target}_model.pkl")
            if os.path.exists(m_path):
                self.models[target] = joblib.load(m_path)
            else:
                logger.warning(f"Model for '{target}' missing at '{m_path}'.")
                
    def predict(
        self,
        image_input: Any,
        sensor_input: Optional[Dict[str, float]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Run complete prediction pipeline on an input image + optional sensor dict.
        
        Returns:
            predictions (Dict[str, Any]): Class predictions, probas, and labels.
            processed_data (Dict[str, Any]): Preprocessed images, feature vector, and diagnostic maps.
        """
        # Step 1: Preprocess Image
        processed_dict = preprocess_image(image_input)
        
        # Step 2: Feature Extraction
        img_features, diagnostic_maps = extract_all_features(processed_dict)
        
        # Merge sensor data if provided
        feature_vector_dict = img_features.copy()
        sensor_active = False
        if sensor_input:
            sensor_active = True
            feature_vector_dict.update(sensor_input)
            
        # Align features to exact training order
        expected_features = self.feature_config['feature_names']
        aligned_vector = []
        for feat_name in expected_features:
            if feat_name in feature_vector_dict:
                aligned_vector.append(float(feature_vector_dict[feat_name]))
            else:
                aligned_vector.append(0.0)  # Default fallback for missing optional sensor
                
        X_vec = np.array(aligned_vector).reshape(1, -1)
        X_scaled = self.scaler.transform(X_vec)
        
        results = {'sensor_active': sensor_active}
        
        for target in ['softness', 'moisture', 'sponginess', 'overall_quality']:
            if target in self.models:
                model = self.models[target]
                class_pred = int(model.predict(X_scaled)[0])
                
                # Check for predict_proba support
                if hasattr(model, "predict_proba"):
                    probas = model.predict_proba(X_scaled)[0].tolist()
                else:
                    probas = [1.0 if i == class_pred else 0.0 for i in range(3)]
                    
                if target == 'overall_quality':
                    label_str = QUALITY_LABEL_MAP.get(class_pred, "Unknown")
                else:
                    label_str = ATTRIBUTE_LABEL_MAP[target].get(class_pred, "Unknown")
                    
                results[target] = {
                    'class': class_pred,
                    'label': label_str,
                    'probabilities': probas
                }
                
        # Generate Textual Quality Summary Explanation
        results['explanation'] = self._generate_explanation(results, img_features)
        
        processed_data = {
            'processed_dict': processed_dict,
            'features': feature_vector_dict,
            'diagnostic_maps': diagnostic_maps
        }
        
        return results, processed_data
        
    def _generate_explanation(self, results: Dict[str, Any], features: Dict[str, float]) -> str:
        """Generate human-readable scientific rationale for predictions."""
        soft = results.get('softness', {}).get('label', 'N/A')
        moist = results.get('moisture', {}).get('label', 'N/A')
        spong = results.get('sponginess', {}).get('label', 'N/A')
        overall = results.get('overall_quality', {}).get('label', 'N/A')
        
        porosity_pct = round(features.get('porosity', 0.0) * 100, 1)
        contrast = round(features.get('glcm_contrast', 0.0), 2)
        homogeneity = round(features.get('glcm_homogeneity', 0.0), 2)
        
        exp = (
            f"The cake crumb structure exhibits a porosity of {porosity_pct}% with a GLCM texture contrast "
            f"of {contrast} and homogeneity of {homogeneity}. Based on these texture metrics, the model evaluates "
            f"the sample as {soft} Softness, {moist} Moisture, and {spong} Sponginess, culminating in an "
            f"Overall Quality rating of **{overall}**."
        )
        return exp
