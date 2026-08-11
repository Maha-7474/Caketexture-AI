"""
Image Preprocessing Module for Cake Quality Assessment using OpenCV.
Handles image loading, validation, noise removal, color space conversion,
cake/crumb ROI segmentation, cropping, and normalization.
"""

import os
import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional
import logging

logger = logging.getLogger("CakeQualityAssessment.Preprocessing")


def load_image(image_path_or_bytes: Any) -> np.ndarray:
    """
    Load an image from a file path or bytes array into an RGB numpy array.
    """
    if isinstance(image_path_or_bytes, str):
        if not os.path.exists(image_path_or_bytes):
            raise FileNotFoundError(f"Image file not found: {image_path_or_bytes}")
        img_bgr = cv2.imread(image_path_or_bytes)
        if img_bgr is None:
            raise ValueError(f"Unable to decode image file: {image_path_or_bytes}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_path_or_bytes, bytes):
        nparr = np.frombuffer(image_path_or_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Unable to decode image bytes.")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_path_or_bytes, np.ndarray):
        img_rgb = image_path_or_bytes.copy()
        if len(img_rgb.shape) == 2:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        elif img_rgb.shape[2] == 4:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_path_or_bytes)}")

    if img_rgb.shape[0] < 50 or img_rgb.shape[1] < 50:
        raise ValueError("Image dimensions too small (must be at least 50x50 pixels).")

    return img_rgb


def resize_image(image: np.ndarray, target_size: Tuple[int, int] = (512, 512)) -> np.ndarray:
    """
    Resize image to standard dimensions (width, height).
    """
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def denoise_image(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply Gaussian blur noise reduction while preserving main structural details.
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def segment_cake_roi(image_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment the main cake/crumb region from background using HSV thresholding and contour detection.
    Returns:
        cropped_roi (np.ndarray): RGB image of the cropped cake crumb ROI.
        mask (np.ndarray): Binary mask where 255 = cake region, 0 = background.
    """
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    # Saturation and Value thresholding to detect non-white/non-black foreground
    _, s_thresh = cv2.threshold(hsv[:, :, 1], 20, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, v_thresh = cv2.threshold(hsv[:, :, 2], 30, 255, cv2.THRESH_BINARY)
    combined_mask = cv2.bitwise_and(s_thresh, v_thresh)

    # Morphological operations to close small gaps within the cake body
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    opened_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel)

    # Find largest contour (the main cake sample)
    contours, _ = cv2.findContours(opened_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(opened_mask)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
        
        # Calculate bounding box with small padding
        x, y, w, h = cv2.boundingRect(largest_contour)
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(image_rgb.shape[1], x + w + pad)
        y2 = min(image_rgb.shape[0], y + h + pad)
        
        cropped_roi = image_rgb[y1:y2, x1:x2]
        cropped_mask = mask[y1:y2, x1:x2]
        
        # Apply mask to clear background outside the cake
        masked_roi = cv2.bitwise_and(cropped_roi, cropped_roi, mask=cropped_mask)
        return masked_roi, cropped_mask
    else:
        # Fallback if no distinct contour found (e.g., image is already cropped crumb)
        logger.warning("No distinct background contour found. Returning full image as ROI.")
        mask = np.ones((image_rgb.shape[0], image_rgb.shape[1]), dtype=np.uint8) * 255
        return image_rgb, mask


def preprocess_image(image_input: Any, target_size: Tuple[int, int] = (512, 512)) -> Dict[str, Any]:
    """
    Complete image preprocessing pipeline.
    
    Returns a dictionary containing:
        - 'raw_image': Standardized raw RGB image
        - 'roi_image': Segmented cropped RGB crumb region
        - 'gray_roi': Grayscale ROI ready for GLCM/LBP
        - 'denoised_gray': Smooth grayscale for noise-free analysis
        - 'mask': Binary segmentation mask
    """
    raw_img = load_image(image_input)
    resized_img = resize_image(raw_img, target_size=target_size)
    roi_img, mask = segment_cake_roi(resized_img)
    
    # Grayscale conversions
    gray_roi = cv2.cvtColor(roi_img, cv2.COLOR_RGB2GRAY)
    denoised_gray = cv2.GaussianBlur(gray_roi, (5, 5), 0)
    
    return {
        'raw_image': resized_img,
        'roi_image': roi_img,
        'gray_roi': gray_roi,
        'denoised_gray': denoised_gray,
        'mask': mask
    }


def save_processed_image(processed_img: np.ndarray, save_path: str) -> None:
    """Save processed ROI image to disk for verification."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img_bgr = cv2.cvtColor(processed_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img_bgr)
    logger.info(f"Saved processed image to: {save_path}")
