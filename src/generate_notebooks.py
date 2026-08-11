"""
Utility script to generate Jupyter / Google Colab notebooks for experimental walkthroughs.
Creates notebooks 01 to 06 with documented steps, executable code cells, and explanations.
"""

import os
import json
import logging

logger = logging.getLogger("CakeQualityAssessment.NotebookGenerator")

def create_notebook(cells, filepath):
    nb = {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    logger.info(f"Notebook created at '{filepath}'")


def markdown_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(True)
    }


def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(True)
    }


def generate_all_notebooks(base_dir):
    nb_dir = os.path.join(base_dir, "notebooks")
    
    # 01_data_collection.ipynb
    nb1_cells = [
        markdown_cell("# Notebook 01: Data Collection & Image Acquisition Guidelines\nAutomated Cake Quality Assessment Project"),
        markdown_cell("## 1. Setup & Environment Verification"),
        code_cell("import os\nimport sys\nsys.path.append('..')\nfrom src.utils import ensure_directories\nfrom src.generate_sample_data import generate_demo_dataset\n\nbase_dir = os.path.abspath('..')\nensure_directories(base_dir)\nprint('Environment initialized successfully.')"),
        markdown_cell("## 2. Generate / Load Dataset Samples"),
        code_cell("generate_demo_dataset(base_dir, num_samples=30)\nimport pandas as pd\ndf_labels = pd.read_csv(os.path.join(base_dir, 'data', 'labels.csv'))\ndf_labels.head()")
    ]
    create_notebook(nb1_cells, os.path.join(nb_dir, "01_data_collection.ipynb"))
    
    # 02_preprocessing.ipynb
    nb2_cells = [
        markdown_cell("# Notebook 02: Image Preprocessing Pipeline\nOpenCV Segmentation, Denoising, and Crumb ROI Extraction"),
        code_cell("import os\nimport sys\nimport cv2\nimport matplotlib.pyplot as plt\nsys.path.append('..')\nfrom src.preprocessing import preprocess_image\n\nbase_dir = os.path.abspath('..')\nsample_path = os.path.join(base_dir, 'data', 'raw', 'sample_001.jpg')\nprocessed = preprocess_image(sample_path)\n\nfig, axes = plt.subplots(1, 3, figsize=(12, 4))\naxes[0].imshow(processed['raw_image'])\naxes[0].set_title('Raw Image')\naxes[1].imshow(processed['roi_image'])\naxes[1].set_title('Cropped Crumb ROI')\naxes[2].imshow(processed['gray_roi'], cmap='gray')\naxes[2].set_title('Grayscale ROI')\nplt.tight_layout()\nplt.show()")
    ]
    create_notebook(nb2_cells, os.path.join(nb_dir, "02_preprocessing.ipynb"))

    # 03_feature_extraction.ipynb
    nb3_cells = [
        markdown_cell("# Notebook 03: Classical Feature Extraction (GLCM, LBP, Color, Crumb Structure)"),
        code_cell("import os\nimport sys\nsys.path.append('..')\nfrom src.preprocessing import preprocess_image\nfrom src.feature_extraction import extract_all_features\nimport pandas as pd\n\nbase_dir = os.path.abspath('..')\nsample_path = os.path.join(base_dir, 'data', 'raw', 'sample_001.jpg')\nproc = preprocess_image(sample_path)\nfeats, maps = extract_all_features(proc)\ndf_feats = pd.DataFrame([feats])\ndf_feats")
    ]
    create_notebook(nb3_cells, os.path.join(nb_dir, "03_feature_extraction.ipynb"))

    # 04_eda.ipynb
    nb4_cells = [
        markdown_cell("# Notebook 04: Exploratory Data Analysis (EDA)"),
        code_cell("import os\nimport sys\nimport pandas as pd\nimport seaborn as sns\nimport matplotlib.pyplot as plt\nsys.path.append('..')\nfrom src.train import extract_dataset_features\n\nbase_dir = os.path.abspath('..')\ndf_merged = extract_dataset_features(base_dir)\n\nplt.figure(figsize=(6, 4))\nsns.countplot(data=df_merged, x='overall_quality', palette='Set2')\nplt.title('Overall Quality Class Distribution')\nplt.show()")
    ]
    create_notebook(nb4_cells, os.path.join(nb_dir, "04_eda.ipynb"))

    # 05_model_training.ipynb
    nb5_cells = [
        markdown_cell("# Notebook 05: Multi-Model Machine Learning Training"),
        code_cell("import os\nimport sys\nsys.path.append('..')\nfrom src.train import train_and_evaluate_all_targets\n\nbase_dir = os.path.abspath('..')\nbest_models, summary, features = train_and_evaluate_all_targets(base_dir)\nprint('Training completed. Best models stored.')")
    ]
    create_notebook(nb5_cells, os.path.join(nb_dir, "05_model_training.ipynb"))

    # 06_model_evaluation.ipynb
    nb6_cells = [
        markdown_cell("# Notebook 06: Model Benchmarking & Performance Evaluation"),
        code_cell("import os\nimport sys\nimport pandas as pd\nsys.path.append('..')\nfrom src.evaluate import evaluate_and_generate_reports\n\nbase_dir = os.path.abspath('..')\ndf_res = evaluate_and_generate_reports(base_dir)\ndf_res")
    ]
    create_notebook(nb6_cells, os.path.join(nb_dir, "06_model_evaluation.ipynb"))


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    generate_all_notebooks(base_dir)
