"""
Utility module for logging, directory management, and constants.
"""

import os
import logging

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("CakeQualityAssessment")

# Define target labels map
QUALITY_LABEL_MAP = {0: "Poor", 1: "Average", 2: "Good"}
ATTRIBUTE_LABEL_MAP = {
    "softness": {0: "Hard", 1: "Medium", 2: "Soft"},
    "moisture": {0: "Dry", 1: "Normal", 2: "Moist"},
    "sponginess": {0: "Dense", 1: "Moderate", 2: "Spongy"}
}

def ensure_directories(base_dir: str):
    """Ensures required folder structure exists."""
    dirs = [
        os.path.join(base_dir, "data", "raw"),
        os.path.join(base_dir, "data", "processed"),
        os.path.join(base_dir, "models"),
        os.path.join(base_dir, "results", "plots"),
        os.path.join(base_dir, "results", "confusion_matrices"),
        os.path.join(base_dir, "notebooks"),
        os.path.join(base_dir, "app")
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("Project directories verified.")
