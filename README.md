# Automated Cake Quality Assessment Using Machine Learning and Image Processing

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)](https://opencv.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)

A complete B.Tech Data Science research system designed to automatically analyze cake crumb cross-sectional images, extract classical texture and morphological features, and predict **Softness**, **Moisture**, **Sponginess**, and **Overall Quality** using machine learning models.

---

## 📌 Key Features

1. **Classical Computer Vision Preprocessing**:
   - Automated cake crumb Region of Interest (ROI) segmentation & cropping via HSV thresholding and contour detection.
   - Gaussian denoising and contrast standardization.
2. **Classical Texture & Microstructure Feature Extraction**:
   - **GLCM (Gray-Level Co-occurrence Matrix)**: Contrast, Dissimilarity, Homogeneity, Energy, Correlation across multiple angles ($0^\circ, 45^\circ, 90^\circ, 135^\circ$).
   - **LBP (Local Binary Patterns)**: Uniform spatial micro-texture histograms, mean, and variance.
   - **Color Statistics**: Mean and standard deviation in RGB and HSV color spaces.
   - **Crumb Structural Porosity**: Air cell pore detection, porosity percentage, pore count, average pore size, pore density, and Canny edge density.
3. **Optional Lab Sensor Data Integration**:
   - Supports optional physical laboratory measurements (Moisture %, Hardness N, Compression %, Elasticity Index) fused with computer vision features.
   - Operates seamlessly in **Image-Only Mode** when sensor hardware is omitted.
4. **Multi-Model Machine Learning Benchmarking**:
   - Trains and evaluates 6 candidate classifiers: Logistic Regression, K-Nearest Neighbors (KNN), Decision Tree, Random Forest, Support Vector Machine (SVM), and XGBoost.
5. **Interactive Research Dashboard (Streamlit)**:
   - Real-time image upload, ROI segmentation diagnostics, KPI probability breakdowns, feature table extraction, and scientific text explanations.

---

## 📁 Repository Structure

```
cake-quality-assessment/
│
├── data/
│   ├── raw/                      # Original uncropped cake images (sample_001.jpg, etc.)
│   ├── processed/                # Processed crumb ROI images
│   ├── labels.csv                # Ground-truth annotations (softness, moisture, sponginess, overall)
│   ├── sensor_data.csv           # Optional lab physical sensor measurements
│   └── features.csv              # Extracted texture feature matrix
│
├── notebooks/
│   ├── 01_data_collection.ipynb  # Image acquisition & protocol walkthrough
│   ├── 02_preprocessing.ipynb    # OpenCV segmentation & ROI filtering
│   ├── 03_feature_extraction.ipynb # GLCM, LBP, Color & Porosity extraction
│   ├── 04_eda.ipynb              # Exploratory Data Analysis & visual analytics
│   ├── 05_model_training.ipynb   # Multi-model ML classifier training
│   └── 06_model_evaluation.ipynb # Benchmarking, F1-scores & confusion matrices
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # OpenCV loading, resizing, denoise & ROI crop
│   ├── feature_extraction.py     # GLCM, LBP, RGB/HSV, Porosity & Edge density
│   ├── sensor_processing.py      # Optional sensor processing & feature fusion
│   ├── train.py                  # Model training pipeline & best model selection
│   ├── evaluate.py               # Accuracy, F1, Precision, Recall & Confusion matrices
│   ├── predict.py                # Inference engine for single sample prediction
│   ├── utils.py                  # Helper functions & logger config
│   └── generate_sample_data.py   # Utility to build demo dataset for end-to-end testing
│
├── models/                       # Trained Joblib models & scalers
│   ├── softness_model.pkl
│   ├── moisture_model.pkl
│   ├── sponginess_model.pkl
│   ├── overall_quality_model.pkl
│   ├── scaler.pkl
│   └── feature_config.pkl
│
├── app/
│   └── app.py                    # Streamlit academic research dashboard
│
├── results/
│   ├── plots/                    # Feature importance charts
│   ├── confusion_matrices/       # Per-target confusion matrices
│   └── model_comparison.csv      # Model evaluation leaderboard
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Ensure Python 3.10+ is installed on your system.

### 2. Install Dependencies
Open your shell/terminal inside the `cake-quality-assessment` directory and run:

```bash
py -3 -m pip install -r requirements.txt
```
*(Or `pip install -r requirements.txt` on Linux/macOS)*

---

## 🚀 Execution Guide

### Step 1: Generate Demo Dataset (Verification Run)
If you want to test the entire pipeline out-of-the-box before adding real cake images:

```bash
py -3 src/generate_sample_data.py
```
*This creates synthetic demo crumb images in `data/raw/` and metadata in `data/labels.csv` marked explicitly as `is_synthetic=True`.*

### Step 2: Extract Features & Train Machine Learning Models
To extract GLCM, LBP, Color, and Crumb features and train the 6 ML models:

```bash
py -3 src/train.py
```

### Step 3: Evaluate & Benchmark Models
To compute Accuracy, Precision, Recall, Weighted F1, Macro F1, generate confusion matrices, and feature importance charts:

```bash
py -3 src/evaluate.py
```

### Step 4: Launch Interactive Streamlit Research Dashboard
To open the user interface in your web browser:

```bash
py -3 -m streamlit run app/app.py
```

---

## 🔬 Real Data Collection Protocol

To replace the demo synthetic dataset with real cake samples:

1. **Sample Preparation**: Cut a clean cross-sectional slice of cake to expose the internal crumb structure.
2. **Photography Setup**:
   - Place slice on a plain matte background (black or neutral gray).
   - Use diffuse LED lighting at $45^\circ$ angles to avoid direct glare or shadows.
   - Maintain constant camera distance (approx. 30 cm perpendicular to slice).
3. **Saving Images**: Save original uncropped images in `data/raw/` as `sample_001.jpg`, `sample_002.jpg`, etc.
4. **Annotating Ground Truth**: Add rows to `data/labels.csv` using the following schema:
   ```csv
   sample_id,image_path,softness,moisture,sponginess,overall_quality
   sample_001,data/raw/sample_001.jpg,2,2,2,2
   sample_002,data/raw/sample_002.jpg,1,1,1,1
   sample_003,data/raw/sample_003.jpg,0,0,0,0
   ```
   - **Softness**: 0 = Hard, 1 = Medium, 2 = Soft
   - **Moisture**: 0 = Dry, 1 = Normal, 2 = Moist
   - **Sponginess**: 0 = Dense, 1 = Moderate, 2 = Spongy
   - **Overall Quality**: 0 = Poor, 1 = Average, 2 = Good
5. **Re-run Training**: Execute `py -3 src/train.py` and `py -3 src/evaluate.py` to retrain models on your real data.

---

## 📊 Target Label & Attribute Definitions

| Target Attribute | Class 0 | Class 1 | Class 2 | Key Predictive Features |
| :--- | :--- | :--- | :--- | :--- |
| **Softness** | Hard | Medium | Soft | GLCM Homogeneity, LBP Variance, RGB Mean |
| **Moisture** | Dry | Normal | Moist | Color Mean Saturation (HSV), GLCM Energy |
| **Sponginess** | Dense | Moderate | Spongy | Porosity %, Pore Count, Avg Pore Size, Edge Density |
| **Overall Quality** | Poor | Average | Good | Combined Softness, Moisture & Sponginess score |

---

## 📄 License & Academic Integrity
This project is developed for B.Tech Data Science research purposes. All synthetic demo components are clearly demarcated to maintain strict academic research ethics.
