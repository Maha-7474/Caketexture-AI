"""
Classical Computer Vision Texture & Crumb Feature Extraction Module.
Extracts:
1. GLCM (Gray-Level Co-occurrence Matrix): Contrast, Dissimilarity, Homogeneity, Energy, Correlation
2. LBP (Local Binary Patterns): Mean, Variance, Uniform Histogram Bins
3. Color Statistics: Mean and Std Dev of RGB & HSV Channels
4. Crumb Microstructure: Porosity, Pore Count, Average Pore Size, Pore Density, Edge Density, Uniformity
"""

import cv2
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import logging

logger = logging.getLogger("CakeQualityAssessment.FeatureExtraction")


def extract_glcm_features(
    gray_image: np.ndarray,
    distances: List[int] = [1, 3, 5],
    angles: List[float] = [0, np.pi/4, np.pi/2, 3*np.pi/4]
) -> Dict[str, float]:
    """
    Extract GLCM features across multiple distances and angles.
    Calculates mean and standard deviation for contrast, dissimilarity, homogeneity, energy, correlation.
    """
    # Ensure 8-bit image
    if gray_image.dtype != np.uint8:
        gray_image = (gray_image * 255).astype(np.uint8)
        
    # Calculate GLCM matrix (quantize levels to 32 for speed and robust co-occurrences)
    glcm = graycomatrix(
        gray_image,
        distances=distances,
        angles=angles,
        levels=256,
        symmetric=True,
        normed=True
    )
    
    properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
    features = {}
    
    for prop in properties:
        val_matrix = graycoprops(glcm, prop)
        features[f'glcm_{prop}'] = float(np.mean(val_matrix))
        features[f'glcm_{prop}_std'] = float(np.std(val_matrix))
        
    return features


def extract_lbp_features(
    gray_image: np.ndarray,
    num_points: int = 8,
    radius: int = 1,
    method: str = 'uniform'
) -> Dict[str, float]:
    """
    Extract Local Binary Pattern (LBP) statistical and histogram features.
    """
    lbp = local_binary_pattern(gray_image, num_points, radius, method=method)
    
    # Calculate histogram of uniform patterns
    n_bins = num_points + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    
    features = {
        'lbp_mean': float(np.mean(lbp)),
        'lbp_variance': float(np.var(lbp)),
        'lbp_skewness': float(np.mean(((lbp - np.mean(lbp)) / (np.std(lbp) + 1e-6)) ** 3))
    }
    
    # Add histogram bins as features
    for i in range(len(hist)):
        features[f'lbp_hist_bin_{i}'] = float(hist[i])
        
    return features


def extract_color_features(rgb_image: np.ndarray) -> Dict[str, float]:
    """
    Extract statistical color features in RGB and HSV color spaces.
    """
    features = {}
    
    # RGB stats
    r, g, b = rgb_image[:, :, 0], rgb_image[:, :, 1], rgb_image[:, :, 2]
    features['color_mean_r'] = float(np.mean(r))
    features['color_mean_g'] = float(np.mean(g))
    features['color_mean_b'] = float(np.mean(b))
    features['color_std_r'] = float(np.std(r))
    features['color_std_g'] = float(np.std(g))
    features['color_std_b'] = float(np.std(b))
    
    # HSV stats
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    features['color_mean_h'] = float(np.mean(h))
    features['color_mean_s'] = float(np.mean(s))
    features['color_mean_v'] = float(np.mean(v))
    features['color_std_h'] = float(np.std(h))
    features['color_std_s'] = float(np.std(s))
    features['color_std_v'] = float(np.std(v))
    
    return features


def extract_crumb_features(
    rgb_image: np.ndarray,
    gray_image: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Extract crumb structural features: porosity, pore count, average pore size, pore density,
    edge density, and texture uniformity.
    Returns feature dict + diagnostic pore binary mask.
    """
    total_pixels = gray_image.shape[0] * gray_image.shape[1]
    valid_mask = mask if mask is not None else np.ones_like(gray_image, dtype=np.uint8) * 255
    valid_area = np.count_nonzero(valid_mask)
    if valid_area == 0:
        valid_area = total_pixels
        
    # Adaptive thresholding to segment dark pore cells within crumb structure
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    pore_mask = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5
    )
    # Mask out background
    pore_mask = cv2.bitwise_and(pore_mask, valid_mask)
    
    # Calculate Porosity (ratio of pore area to valid crumb area)
    pore_pixels = np.count_nonzero(pore_mask)
    porosity = float(pore_pixels / valid_area)
    
    # Find individual pore contours to measure pore count and size distribution
    contours, _ = cv2.findContours(pore_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_pore_area = 3  # Ignore tiny noise artifacts
    valid_pores = [c for c in contours if cv2.contourArea(c) >= min_pore_area]
    
    pore_count = len(valid_pores)
    pore_sizes = [cv2.contourArea(c) for c in valid_pores]
    avg_pore_size = float(np.mean(pore_sizes)) if pore_sizes else 0.0
    pore_density = float(pore_count / (valid_area / 10000.0))  # pores per 100x100 px block
    
    # Edge density using Canny edge detection
    edges = cv2.Canny(gray_image, 50, 150)
    edges = cv2.bitwise_and(edges, valid_mask)
    edge_density = float(np.count_nonzero(edges) / valid_area)
    
    # Texture uniformity (1 / (1 + grayscale variance))
    gray_var = float(np.var(gray_image[valid_mask > 0])) if np.any(valid_mask > 0) else float(np.var(gray_image))
    texture_uniformity = float(1.0 / (1.0 + (gray_var / 100.0)))
    
    features = {
        'porosity': porosity,
        'pore_count': float(pore_count),
        'avg_pore_size': avg_pore_size,
        'pore_density': pore_density,
        'edge_density': edge_density,
        'texture_uniformity': texture_uniformity
    }
    
    return features, pore_mask, edges


def extract_all_features(processed_dict: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """
    Unified extractor combining GLCM, LBP, Color, and Crumb structure features.
    
    Returns:
        feature_dict (Dict[str, float]): Named extracted numerical features.
        diagnostic_maps (Dict[str, np.ndarray]): Intermediate images for visualization (pore mask, edges, LBP).
    """
    gray_img = processed_dict['gray_roi']
    roi_img = processed_dict['roi_image']
    mask = processed_dict['mask']
    
    # Extract feature components
    glcm_feats = extract_glcm_features(gray_img)
    lbp_feats = extract_lbp_features(gray_img)
    color_feats = extract_color_features(roi_img)
    crumb_feats, pore_mask, edges = extract_crumb_features(roi_img, gray_img, mask)
    
    # Merge into a single flat dictionary
    all_features = {}
    all_features.update(glcm_feats)
    all_features.update(lbp_feats)
    all_features.update(color_feats)
    all_features.update(crumb_feats)
    
    diagnostic_maps = {
        'pore_mask': pore_mask,
        'edges': edges
    }
    
    return all_features, diagnostic_maps
