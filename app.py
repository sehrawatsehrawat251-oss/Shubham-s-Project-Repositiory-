import streamlit as st
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# ==========================================
# Page Configuration
# ==========================================
st.set_page_config(
    page_title="Crypto ML Pipeline",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# Custom CSS for Styling
# ==========================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        font-weight: bold;
    }
    .info-box {
        background-color: #e8f4f8;
        border-left: 5px solid #1f77b4;
        padding: 1rem;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# Title & Introduction
# ==========================================
st.markdown('<div class="main-header">₿ Cryptocurrency ML Pipeline</div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #666; margin-bottom: 2rem;">
    <em>Unsupervised Clustering & Supervised Prediction using K-Means, PCA & Random Forest</em>
</div>
""", unsafe_allow_html=True)

# ==========================================
# Sidebar Controls
# ==========================================
st.sidebar.header("⚙️ Configuration Panel")

# Data Source Selection
st.sidebar.subheader("📊 Data Source")
data_source = st.sidebar.radio(
    "Select Data Source:",
    ["Generate Synthetic Data", "Upload CSV File"]
)

uploaded_file = None
if data_source == "Upload CSV File":
    uploaded_file = st.sidebar.file_uploader("Upload your crypto dataset (CSV)", type=['csv'])
    st.sidebar.info("CSV must have 'coin_id' as index with price change columns.")

# Model Parameters
st.sidebar.subheader("🤖 Model Parameters")
n_clusters = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=10, value=4)
n_estimators = st.sidebar.slider("Random Forest Trees", min_value=50, max_value=300, value=100, step=50)
max_depth = st.sidebar.selectbox("Max Depth", [None, 5, 10, 15, 20])

# PCA Settings
st.sidebar.subheader("📉 PCA Settings")
n_components = st.sidebar.slider("PCA Components", min_value=2, max_value=7, value=3)

# Action Buttons
st.sidebar.markdown("---")
run_pipeline = st.sidebar.button("🚀 Run Full Pipeline", type="primary")

# ==========================================
# Session State Initialization
# ==========================================
if 'df_market_data' not in st.session_state:
    st.session_state.df_market_data = None
if 'pipeline_run' not in st.session_state:
    st.session_state.pipeline_run = False

# ==========================================
# Helper Functions
# ==========================================
def generate_synthetic_data():
    """Generate realistic synthetic cryptocurrency data."""
    mock_coins = [
        'bitcoin', 'ethereum', 'tether', 'ripple', 'bitcoin-cash', 'binancecoin',
        'chainlink', 'cardano', 'litecoin', 'bitcoin-cash-sv', 'stellar', 'usd-coin',
        'eos', 'monero', 'tron', 'cosmos', 'tezos', 'iota', 'maker', 'neo', 'dash',
        'ethereum-classic', 'zcash', 'vechain', 'dogecoin', 'theta-token', 'ontology',
        'ftx-token', 'huobi-token', 'algorand', 'chiliz', 'enjincoin', 'basic-attention-token'
    ]

    np.random.seed(42)
    mock_data = {
        'price_change_percentage_24h': np.random.normal(-0.2, 2.5, len(mock_coins)),
        'price_change_percentage_7d': np.random.normal(4.5, 6.0, len(mock_coins)),
        'price_change_percentage_14d': np.random.normal(0.2, 8.5, len(mock_coins)),
        'price_change_percentage_30d': np.random.normal(1.5, 26.0, len(mock_coins)),
        'price_change_percentage_60d': np.random.normal(-0.1, 47.0, len(mock_coins)),
        'price_change_percentage_200d': np.random.normal(230.0, 430.0, len(mock_coins)),
        'price_change_percentage_1y': np.random.normal(340.0, 1200.0, len(mock_coins))
    }
    df = pd.DataFrame(mock_data, index=pd.Index(mock_coins, name='coin_id'))
    return df

def find_elbow_point(k_vals, inertias):
    """Geometric elbow point finder."""
    coords = np.vstack((k_vals, inertias)).T
    first_pt = coords[0]
    line_vec = coords[-1] - first_pt
    line_vec_norm = line_vec / np.sqrt(np.sum(line_vec**2))
    vec_from_first = coords - first_pt
    scalar_proj = np.dot(vec_from_first, line_vec_norm)
    proj_vector = np.outer(scalar_proj, line_vec_norm)
    vec_to_line = vec_from_first - proj_vector
    dist_to_line = np.sqrt(np.sum(vec_to_line**2, axis=1))
    return k_vals[np.argmax(dist_to_line)]

def plot_elbow_curve(k_values, inertia, inertia_pca, optimal_k):
    """Create elbow curve visualization."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(k_values, inertia, marker='o', color='royalblue', linewidth=2.5, label='Original Scaled Data')
    ax.plot(k_values, inertia_pca, marker='s', color='orange', linewidth=2.5, linestyle='--', label='PCA-Reduced Data')
    ax.axvline(x=optimal_k, color='red', linestyle=':', linewidth=2, label=f'Optimal k = {optimal_k}')
    ax.set_title("Elbow Method: Original vs PCA-Reduced Space", fontsize=14, weight='bold')
    ax.set_xlabel("Number of Clusters (k)", fontsize=12)
    ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_feature_importance(features, importances):
    """Create feature importance bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sorted_idx = np.argsort(importances)
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(features)))
    ax.barh([features[i] for i in sorted_idx], importances[sorted_idx], color=colors, edgecolor='black', alpha=0.8)
    ax.set_title("Random Forest Predictor: Feature Importance", fontsize=14, weight='bold')
    ax.set_xlabel("Relative Importance", fontsize=12)
    ax.set_ylabel("Trend Feature Duration", fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    return fig

def plot_clusters_original(df_clustered):
    """Plot clusters in original feature space."""
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        df_clustered['price_change_percentage_24h'],
        df_clustered['price_change_percentage_7d'],
        c=df_clustered['crypto_cluster'],
        cmap='viridis',
        s=150,
        alpha=0.85,
        edgecolors='w',
        linewidth=1
    )
    # Add coin labels
    for idx, row in df_clustered.iterrows():
        ax.annotate(idx[:8], (row['price_change_percentage_24h'], row['price_change_percentage_7d']),
                   fontsize=7, alpha=0.7)
    ax.set_title("K-Means Clusters (Original High-Dim Space)", fontsize=14, weight='bold')
    ax.set_xlabel("Price Change Percentage (24h)", fontsize=12)
    ax.set_ylabel("Price Change Percentage (7d)", fontsize=12)
    plt.colorbar(scatter, ax=ax, label='Cluster')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_clusters_pca(df_pca_clustered):
    """Plot clusters in PCA space."""
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        df_pca_clustered['PC1'],
        df_pca_clustered['PC2'],
        c=df_pca_clustered['crypto_cluster'],
        cmap='viridis',
        s=150,
        alpha=0.85,
        edgecolors='w',
        linewidth=1
    )
    ax.set_title("K-Means Clusters (PCA-Reduced Dimensionality)", fontsize=14, weight='bold')
    ax.set_xlabel("Principal Component 1 (PC1)", fontsize=12)
    ax.set_ylabel("Principal Component 2 (PC2)", fontsize=12)
    plt.colorbar(scatter, ax=ax, label='Cluster')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_confusion_matrix(y_true, y_pred):
    """Plot confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    ax.set_title("Confusion Matrix", fontsize=14, weight='bold')
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    plt.tight_layout()
    return fig

# ==========================================
# Data Loading Section
# ==========================================
st.markdown('<div class="sub-header">📥 Step 1: Data Loading & Exploration</div>', unsafe_allow_html=True)

if data_source == "Generate Synthetic Data":
    df_market_data = generate_synthetic_data()
    st.success("✅ Synthetic cryptocurrency dataset generated with 33 coins and 7 features.")
else:
    if uploaded_file is not None:
        try:
            df_market_data = pd.read_csv(uploaded_file, index_col="coin_id")
            st.success(f"✅ Dataset loaded successfully! Shape: {df_market_data.shape}")
        except Exception as e:
            st.error(f"❌ Error loading file: {e}")
            df_market_data = generate_synthetic_data()
            st.warning("⚠️ Falling back to synthetic data.")
    else:
        st.info("📤 Please upload a CSV file or switch to synthetic data generation.")
        df_market_data = generate_synthetic_data()
        st.warning("⚠️ No file uploaded. Using synthetic data for demonstration.")

st.session_state.df_market_data = df_market_data

# Display dataset info
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Coins", len(df_market_data))
with col2:
    st.metric("Features", len(df_market_data.columns))
with col3:
    st.metric("Missing Values", df_market_data.isnull().sum().sum())

with st.expander("🔍 View Dataset Preview & Statistics"):
    tab1, tab2 = st.tabs(["📋 Data Preview", "📊 Statistics"])
    with tab1:
        st.dataframe(df_market_data.head(10), use_container_width=True)
    with tab2:
        st.dataframe(df_market_data.describe(), use_container_width=True)

# ==========================================
# Pipeline Execution
# ==========================================
if run_pipeline or st.session_state.pipeline_run:
    st.session_state.pipeline_run = True

    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()

    # Step 2: Preprocessing
    status_text.text("Step 2: Preprocessing & Standardization...")
    progress_bar.progress(10)

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_market_data)
    df_scaled = pd.DataFrame(
        scaled_data,
        columns=df_market_data.columns,
        index=df_market_data.index
    )

    # Step 3: Elbow Method
    status_text.text("Step 3: Finding optimal clusters with Elbow Method...")
    progress_bar.progress(25)

    inertia = []
    k_values = list(range(1, 12))
    for k in k_values:
        kmeans_model = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans_model.fit(df_scaled)
        inertia.append(kmeans_model.inertia_)

    # Use user-selected or auto-detected optimal k
    auto_optimal_k = find_elbow_point(k_values, inertia)
    optimal_k = n_clusters  # Use sidebar value

    # Step 4: K-Means Clustering (Original Data)
    status_text.text("Step 4: Clustering with K-Means...")
    progress_bar.progress(40)

    kmeans_original = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
    kmeans_original.fit(df_scaled)

    df_clustered_original = df_market_data.copy()
    df_clustered_original['crypto_cluster'] = kmeans_original.labels_

    # Step 5: PCA
    status_text.text("Step 5: Dimensionality Reduction with PCA...")
    progress_bar.progress(55)

    pca = PCA(n_components=n_components, random_state=42)
    pca_features = pca.fit_transform(df_scaled)
    explained_variance = pca.explained_variance_ratio_
    total_variance = explained_variance.sum() * 100

    df_pca = pd.DataFrame(
        pca_features,
        columns=[f'PC{i+1}' for i in range(pca_features.shape[1])],
        index=df_scaled.index
    )

    # Step 6: Elbow on PCA Data
    inertia_pca = []
    for k in k_values:
        kmeans_pca_model = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans_pca_model.fit(df_pca)
        inertia_pca.append(kmeans_pca_model.inertia_)

    # Step 7: K-Means on PCA Data
    kmeans_pca = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
    kmeans_pca.fit(df_pca)

    df_pca_clustered = df_pca.copy()
    df_pca_clustered['crypto_cluster'] = kmeans_pca.labels_

    # Crosstab
    comparison_df = pd.DataFrame({
        'Original_Cluster': kmeans_original.labels_,
        'PCA_Cluster': kmeans_pca.labels_
    })
    crosstab = pd.crosstab(comparison_df['Original_Cluster'], comparison_df['PCA_Cluster'])

    # Step 8: Supervised Learning
    status_text.text("Step 8: Training Random Forest Classifier...")
    progress_bar.progress(75)

    df_market_data['is_positive_24h'] = (df_market_data['price_change_percentage_24h'] > 0).astype(int)

    features = [
        'price_change_percentage_14d',
        'price_change_percentage_30d',
        'price_change_percentage_60d',
        'price_change_percentage_200d',
        'price_change_percentage_1y'
    ]

    X = df_market_data[features]
    y = df_market_data['is_positive_24h']

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42,
        max_depth=max_depth
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(classifier, X, y, cv=cv, scoring='accuracy')

    classifier.fit(X, y)
    y_pred = classifier.predict(X)

    # Save model
    model_filename = 'random_forest_classifier_crypto.joblib'
    joblib.dump(classifier, model_filename)

    progress_bar.progress(100)
    status_text.text("✅ Pipeline completed successfully!")

    # ==========================================
    # Results Display
    # ==========================================
    st.markdown("---")
    st.markdown('<div class="sub-header">📊 Results & Visualizations</div>', unsafe_allow_html=True)

    # Metrics Row
    st.markdown("#### 📈 Key Metrics")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Optimal Clusters (k)", optimal_k)
    with m2:
        st.metric("PCA Variance Explained", f"{total_variance:.1f}%")
    with m3:
        st.metric("Mean CV Accuracy", f"{cv_scores.mean()*100:.1f}%")
    with m4:
        st.metric("Training Accuracy", f"{accuracy_score(y, y_pred)*100:.1f}%")

    # Tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 Clustering Analysis",
        "📉 PCA & Dimensionality",
        "🤖 Supervised Learning",
        "📋 Cluster Details",
        "💾 Model Export"
    ])

    # Tab 1: Clustering Analysis
    with tab1:
        st.markdown("##### Elbow Curve & Cluster Distribution")

        col1, col2 = st.columns(2)
        with col1:
            fig_elbow = plot_elbow_curve(k_values, inertia, inertia_pca, optimal_k)
            st.pyplot(fig_elbow)

        with col2:
            st.markdown("**Cluster Distribution (Original Data)**")
            cluster_counts = df_clustered_original['crypto_cluster'].value_counts().sort_index()
            st.bar_chart(cluster_counts)

            st.markdown("**Auto-detected Elbow Point:**")
            st.info(f"Mathematical elbow detected at k = {auto_optimal_k}")
            st.caption(f"User selected: k = {optimal_k}")

        st.markdown("##### Cluster Visualizations")
        col3, col4 = st.columns(2)
        with col3:
            fig_clusters_orig = plot_clusters_original(df_clustered_original)
            st.pyplot(fig_clusters_orig)
        with col4:
            fig_clusters_pca = plot_clusters_pca(df_pca_clustered)
            st.pyplot(fig_clusters_pca)

    # Tab 2: PCA Analysis
    with tab2:
        st.markdown("##### Principal Component Analysis")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Explained Variance Ratio**")
            variance_df = pd.DataFrame({
                'Component': [f'PC{i+1}' for i in range(len(explained_variance))],
                'Variance Ratio': explained_variance,
                'Cumulative': np.cumsum(explained_variance)
            })
            st.dataframe(variance_df, use_container_width=True)

        with col2:
            fig_var, ax_var = plt.subplots(figsize=(8, 5))
            ax_var.bar(variance_df['Component'], variance_df['Variance Ratio'], color='steelblue', alpha=0.7)
            ax_var.plot(variance_df['Component'], variance_df['Cumulative'], color='red', marker='o', linewidth=2)
            ax_var.set_title("PCA Scree Plot", fontsize=14, weight='bold')
            ax_var.set_xlabel("Principal Component")
            ax_var.set_ylabel("Explained Variance Ratio")
            ax_var.legend(['Cumulative', 'Individual'])
            ax_var.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_var)

        st.markdown("**PCA Transformed Data Sample**")
        st.dataframe(df_pca.head(10), use_container_width=True)

        st.markdown("**Cluster Stability Check (Original vs PCA)**")
        st.dataframe(crosstab, use_container_width=True)

    # Tab 3: Supervised Learning
    with tab3:
        st.markdown("##### Random Forest Classification Results")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Cross-Validation Scores**")
            cv_df = pd.DataFrame({
                'Fold': [f'Fold {i+1}' for i in range(len(cv_scores))],
                'Accuracy': cv_scores
            })
            st.dataframe(cv_df, use_container_width=True)
            st.metric("Mean CV Accuracy", f"{cv_scores.mean()*100:.2f}%", 
                     delta=f"±{cv_scores.std()*100:.2f}%")

        with col2:
            st.markdown("**Classification Report**")
            report = classification_report(y, y_pred, output_dict=True, zero_division=0)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df, use_container_width=True)

        st.markdown("**Feature Importance**")
        fig_feat = plot_feature_importance(features, classifier.feature_importances_)
        st.pyplot(fig_feat)

        st.markdown("**Confusion Matrix**")
        fig_cm = plot_confusion_matrix(y, y_pred)
        st.pyplot(fig_cm)

    # Tab 4: Cluster Details
    with tab4:
        st.markdown("##### Detailed Cluster Assignments")

        for cluster_id in sorted(df_clustered_original['crypto_cluster'].unique()):
            with st.expander(f"🔹 Cluster {cluster_id} - Members & Stats"):
                cluster_data = df_clustered_original[df_clustered_original['crypto_cluster'] == cluster_id]
                st.markdown(f"**Coins in Cluster {cluster_id}:** {', '.join(cluster_data.index.tolist())}")
                st.markdown("**Cluster Statistics:**")
                st.dataframe(cluster_data.drop('crypto_cluster', axis=1).describe(), use_container_width=True)

    # Tab 5: Model Export
    with tab5:
        st.markdown("##### Model Persistence")

        st.markdown("""
        <div class="info-box">
            <strong>💡 Tip:</strong> The trained Random Forest model has been saved as <code>random_forest_classifier_crypto.joblib</code>.
            You can download it below and load it later using:
            <br><br>
            <code>import joblib<br>model = joblib.load('random_forest_classifier_crypto.joblib')</code>
        </div>
        """, unsafe_allow_html=True)

        if os.path.exists(model_filename):
            with open(model_filename, 'rb') as f:
                st.download_button(
                    label="📥 Download Trained Model",
                    data=f,
                    file_name=model_filename,
                    mime="application/octet-stream"
                )

        st.markdown("##### Make Predictions")
        st.markdown("Enter feature values to predict if 24h return will be positive:")

        pred_cols = st.columns(len(features))
        input_values = []
        for i, feature in enumerate(features):
            with pred_cols[i]:
                val = st.number_input(
                    feature.replace('price_change_percentage_', '').upper(),
                    value=0.0,
                    step=0.1,
                    key=f"pred_{feature}"
                )
                input_values.append(val)

        if st.button("🔮 Predict"):
            input_array = np.array(input_values).reshape(1, -1)
            prediction = classifier.predict(input_array)[0]
            proba = classifier.predict_proba(input_array)[0]

            if prediction == 1:
                st.success(f"📈 Prediction: POSITIVE 24h Return (Confidence: {proba[1]*100:.1f}%)")
            else:
                st.error(f"📉 Prediction: NEGATIVE 24h Return (Confidence: {proba[0]*100:.1f}%)")

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; padding: 1rem;">
        <em>Built with ❤️ using Streamlit | Cryptocurrency ML Pipeline</em>
    </div>
    """, unsafe_allow_html=True)

else:
    st.info("👈 Configure your settings in the sidebar and click **Run Full Pipeline** to start the analysis.")

    st.markdown("""
    ### 📖 Pipeline Overview

    This application implements a complete ML pipeline for cryptocurrency market analysis:

    1. **📥 Data Loading**: Load synthetic or real crypto market data
    2. **⚙️ Preprocessing**: Standardize features using StandardScaler
    3. **🔍 Unsupervised Learning**: 
       - Elbow method for optimal k detection
       - K-Means clustering on original and PCA-reduced data
    4. **📉 Dimensionality Reduction**: PCA to 3 components
    5. **🤖 Supervised Learning**: 
       - Random Forest classifier with 5-Fold Stratified CV
       - Feature importance analysis
    6. **📊 Visualization**: Interactive plots and cluster analysis
    7. **💾 Model Export**: Save trained model with joblib

    ### 🎯 Goal
    Predict whether a cryptocurrency will have a positive 24-hour return 
    using only mid-to-long term price trend indicators.
    """)