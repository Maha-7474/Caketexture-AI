"""
Caketecture AI - Automated Cake & Bread Quality & Moistness Assessment Web Application.
Seamless, High-Contrast Consumer Web Application for Texture & Quality Inspection.
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Add parent directory to python path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import ensure_directories, QUALITY_LABEL_MAP, ATTRIBUTE_LABEL_MAP
from src.generate_sample_data import generate_demo_dataset
from src.train import train_and_evaluate_all_targets
from src.predict import CakeQualityPredictor

st.set_page_config(
    page_title="Caketecture AI | Cake & Bread Moistness Analyzer",
    page_icon="🍰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ensure_directories(BASE_DIR)


def check_and_initialize_models():
    """Ensure models exist; initialize if missing."""
    models_exist = (
        os.path.exists(os.path.join(BASE_DIR, "models", "softness_model.pkl")) and
        os.path.exists(os.path.join(BASE_DIR, "models", "scaler.pkl"))
    )
    if not models_exist:
        with st.spinner("Setting up AI engine & training texture models..."):
            generate_demo_dataset(BASE_DIR, num_samples=30)
            train_and_evaluate_all_targets(BASE_DIR)


check_and_initialize_models()


@st.cache_resource
def get_predictor():
    models_dir = os.path.join(BASE_DIR, "models")
    return CakeQualityPredictor(models_dir)


predictor = get_predictor()

# --- TOP NAVIGATION & BRANDING ---
st.title("🍰 Caketecture AI")
st.caption("Automated Cake & Bread Moistness, Softness, Sponginess & Quality Assessment System")

# Seamless Top Navigation Bar Tabs
tab_home, tab_upload, tab_accuracy = st.tabs([
    "🏠 Home & Overview",
    "📷 Upload Image & Scan",
    "📈 ML Model Accuracy"
])


# ==========================================
# 1. HOME TAB
# ==========================================
with tab_home:
    st.markdown("### 🌟 Welcome to Caketecture AI")
    st.write("Instantly evaluate internal crumb texture, moisture level, softness rating, and overall quality by uploading a picture of your cake or bread slice.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("💧 **Moistness Scanner**\nDetects internal moisture retention (Dry, Normal, Moist) using surface color balance and reflectance analytics.")
        
    with col2:
        st.success("🍞 **Crumb Structure Analysis**\nMeasures air cell porosity, pore density, and edge smoothness for precise softness & sponginess evaluation.")
        
    with col3:
        st.warning("⭐ **Quality Assessment**\nPredicts an overall freshness rating powered by benchmarked Machine Learning algorithms.")

    st.markdown("---")
    st.markdown("### 🎯 How It Works")
    st.markdown("""
    1. **Upload Image**: Take a clear picture of the cross-section / crumb structure of your cake or bread.
    2. **AI Texture Extraction**: Computer vision algorithms extract GLCM contrast, LBP micro-patterns, and pore density.
    3. **Instant Quality Report**: View predictions for **Moisture**, **Softness**, **Sponginess**, and **Overall Freshness Quality**.
    """)


# ==========================================
# 2. UPLOAD & SCAN TAB
# ==========================================
with tab_upload:
    st.markdown("### 📷 Upload Cake or Bread Slice Image")
    st.write("Upload a cross-sectional picture of the crumb structure to scan moistness and physical quality attributes.")
    
    input_source = st.radio(
        "Choose Image Input Source:",
        ["Upload File From Computer", "Select Demo Cake Sample Image"],
        horizontal=True
    )
    
    selected_image = None
    
    if input_source == "Upload File From Computer":
        uploaded_file = st.file_uploader("Choose cake or bread crumb image...", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            selected_image = Image.open(uploaded_file)
    else:
        raw_dir = os.path.join(BASE_DIR, "data", "raw")
        if os.path.exists(raw_dir):
            samples = [f for f in os.listdir(raw_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
            if samples:
                choice = st.selectbox("Select demo sample image:", samples)
                selected_image = Image.open(os.path.join(raw_dir, choice))

    st.markdown("---")
    
    if selected_image is not None:
        img_np = np.array(selected_image.convert("RGB"))
        
        with st.spinner("Processing image, analyzing crumb pores & running ML classifiers..."):
            results, processed_data = predictor.predict(img_np)
            
        moist_info = results.get('moisture', {})
        soft_info = results.get('softness', {})
        spong_info = results.get('sponginess', {})
        overall_info = results.get('overall_quality', {})
        
        st.markdown("### 📊 Predicted Quality Results")
        
        m1, m2, m3, m4 = st.columns(4)
        
        with m1:
            moist_lbl = moist_info.get('label', 'N/A')
            moist_conf = max(moist_info.get('probabilities', [0])) * 100
            st.metric("💧 Moisture Level", moist_lbl, f"{moist_conf:.1f}% confidence")
            
        with m2:
            soft_lbl = soft_info.get('label', 'N/A')
            soft_conf = max(soft_info.get('probabilities', [0])) * 100
            st.metric("🍞 Softness Rating", soft_lbl, f"{soft_conf:.1f}% confidence")
            
        with m3:
            spong_lbl = spong_info.get('label', 'N/A')
            spong_conf = max(spong_info.get('probabilities', [0])) * 100
            st.metric("🧼 Sponginess Index", spong_lbl, f"{spong_conf:.1f}% confidence")
            
        with m4:
            overall_lbl = overall_info.get('label', 'N/A')
            st.metric("⭐ Overall Quality", overall_lbl, "Texture Rating")

        st.markdown("---")
        
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.markdown("#### 1. Input Image")
            st.image(processed_data['processed_dict']['raw_image'], use_container_width=True)
            
        with col_right:
            st.markdown("#### 2. Air Cell Pore Detection Mask")
            st.image(processed_data['diagnostic_maps']['pore_mask'], caption="Micro-Structure Pore Map", use_container_width=True)

        st.markdown("---")
        st.markdown("#### 💡 Scientific Texture Rationale")
        st.info(results.get('explanation', ''))
        
        st.markdown("#### 🔬 Extracted Texture Feature Metrics")
        feats = processed_data['features']
        df_display = pd.DataFrame([
            {"Feature Metric": "Porosity (%)", "Calculated Value": f"{feats.get('porosity', 0)*100:.2f}%"},
            {"Feature Metric": "Pore Count", "Calculated Value": f"{feats.get('pore_count', 0):.0f}"},
            {"Feature Metric": "Average Pore Size", "Calculated Value": f"{feats.get('avg_pore_size', 0):.2f} px"},
            {"Feature Metric": "GLCM Contrast (Roughness)", "Calculated Value": f"{feats.get('glcm_contrast', 0):.2f}"},
            {"Feature Metric": "GLCM Homogeneity (Smoothness)", "Calculated Value": f"{feats.get('glcm_homogeneity', 0):.4f}"},
            {"Feature Metric": "Color Saturation Mean", "Calculated Value": f"{feats.get('color_mean_s', 0):.2f}"}
        ])
        st.dataframe(df_display, use_container_width=True, hide_index=True)


# ==========================================
# 3. ML ACCURACY TAB
# ==========================================
with tab_accuracy:
    st.markdown("### 📈 Machine Learning Model Accuracy & Benchmarking")
    st.write("Performance metrics evaluated across **Decision Tree**, **XGBoost**, **Logistic Regression**, and **Random Forest** algorithms.")
    
    comp_csv = os.path.join(BASE_DIR, "results", "model_comparison.csv")
    if not os.path.exists(comp_csv):
        from compare_models_viz import run_model_comparison_viz
        run_model_comparison_viz(BASE_DIR)
        
    if os.path.exists(comp_csv):
        df_comp = pd.read_csv(comp_csv)
        target_models = ['Decision Tree', 'XGBoost', 'Logistic Regression', 'Random Forest']
        df_filtered = df_comp[df_comp['Model'].isin(target_models)].copy()
        
        # Format percentage metrics cleanly
        df_filtered['Accuracy'] = df_filtered['Accuracy'].apply(lambda x: f"{x*100:.1f}%" if x <= 1.0 else f"{x:.1f}%")
        df_filtered['Precision'] = df_filtered['Precision'].apply(lambda x: f"{x*100:.1f}%" if x <= 1.0 else f"{x:.1f}%")
        df_filtered['Recall'] = df_filtered['Recall'].apply(lambda x: f"{x*100:.1f}%" if x <= 1.0 else f"{x:.1f}%")
        df_filtered['Weighted_F1'] = df_filtered['Weighted_F1'].apply(lambda x: f"{x*100:.1f}%" if x <= 1.0 else f"{x:.1f}%")
        df_filtered['Macro_F1'] = df_filtered['Macro_F1'].apply(lambda x: f"{x*100:.1f}%" if x <= 1.0 else f"{x:.1f}%")
        
        st.markdown("#### 1. Classifier Performance Table")
        st.dataframe(df_filtered, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        st.markdown("#### 2. Accuracy Comparison Visual Chart")
        viz_path = os.path.join(BASE_DIR, "results", "plots", "model_accuracy_comparison.png")
        if not os.path.exists(viz_path):
            from compare_models_viz import run_model_comparison_viz
            run_model_comparison_viz(BASE_DIR)
            
        if os.path.exists(viz_path):
            st.image(viz_path, caption="Accuracy (%) Comparison Across ML Classifiers", use_container_width=True)
