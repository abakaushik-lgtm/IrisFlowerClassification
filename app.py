import streamlit as st
import pandas as pd
import numpy as np
import datetime
import time
from utils import (
    load_iris_data,
    get_train_test_data,
    train_model,
    evaluate_model,
    plot_pairplot,
    plot_correlation_heatmap,
    plot_box_plots,
    plot_violin_plots,
    plot_histograms,
    plot_confusion_matrix_heatmap,
    plot_feature_importance_chart,
    plot_model_comparison_bar
)

# Page configuration
st.set_page_config(
    page_title="Iris Classify Pro",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State
if 'data_loaded' not in st.session_state:
    df, iris = load_iris_data()
    st.session_state.df = df
    st.session_state.iris = iris
    st.session_state.data_loaded = True

df = st.session_state.df
iris = st.session_state.iris
X_train, X_test, y_train, y_test = get_train_test_data(df)

if 'models' not in st.session_state:
    st.session_state.models = {}
    st.session_state.results = {}
    # Default Hyperparameters
    st.session_state.hyperparams = {
        "Logistic Regression": {"C": 1.0, "max_iter": 200},
        "K-Nearest Neighbors": {"n_neighbors": 5, "weights": "uniform"},
        "Decision Tree": {"max_depth": 4, "criterion": "gini"},
        "Random Forest": {"n_estimators": 100, "max_depth": 4}
    }
    # Initial Training
    for m_name in st.session_state.hyperparams:
        model = train_model(m_name, X_train, y_train, **st.session_state.hyperparams[m_name])
        metrics = evaluate_model(model, X_test, y_test, list(iris.target_names))
        st.session_state.models[m_name] = model
        st.session_state.results[m_name] = metrics

if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# Custom CSS for Glassmorphism, Theme compatibility, and Hero Section Animations
st.markdown("""
<style>
    /* Font style overrides */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Hero Banner Styling */
    .hero-section {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        color: white !important;
        padding: 3rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px -10px rgba(124, 58, 237, 0.4);
        position: relative;
        overflow: hidden;
    }
    
    .hero-section h1 {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        color: white !important;
        animation: fadeInDown 0.8s ease-out;
    }
    
    .hero-section p {
        font-size: 1.2rem;
        font-weight: 300;
        opacity: 0.9;
        margin-bottom: 0;
        animation: fadeInUp 0.8s ease-out 0.2s both;
    }
    
    /* Glassmorphic KPI Cards */
    .kpi-container {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1.25rem;
        margin-bottom: 2rem;
    }
    
    .kpi-card {
        background: rgba(120, 120, 120, 0.05);
        border: 1px solid rgba(120, 120, 120, 0.15);
        border-left: 5px solid #6366f1;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.3s ease;
    }
    
    .kpi-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 24px rgba(99, 102, 241, 0.15);
        border-color: rgba(99, 102, 241, 0.3);
    }
    
    .kpi-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #8b5cf6;
    }
    
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    
    .kpi-desc {
        font-size: 0.75rem;
        opacity: 0.7;
        margin-top: 0.25rem;
    }
    
    /* Result card styling */
    .result-card {
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.05);
        transition: all 0.3s ease;
    }
    
    .setosa-card {
        background: linear-gradient(135deg, rgba(99, 110, 250, 0.08) 0%, rgba(99, 110, 250, 0.18) 100%);
        border: 1px solid rgba(99, 110, 250, 0.3);
        border-left: 8px solid #636EFA;
    }
    
    .versicolor-card {
        background: linear-gradient(135deg, rgba(239, 85, 59, 0.08) 0%, rgba(239, 85, 59, 0.18) 100%);
        border: 1px solid rgba(239, 85, 59, 0.3);
        border-left: 8px solid #EF553B;
    }
    
    .virginica-card {
        background: linear-gradient(135deg, rgba(0, 204, 150, 0.08) 0%, rgba(0, 204, 150, 0.18) 100%);
        border: 1px solid rgba(0, 204, 150, 0.3);
        border-left: 8px solid #00CC96;
    }
    
    .result-species {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
        text-transform: capitalize;
    }
    
    .result-confidence {
        font-size: 1.1rem;
        font-weight: 500;
        opacity: 0.9;
    }

    /* Keyframe Animations */
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# Helper function to find best model
def get_best_model_details():
    best_acc = 0.0
    best_m = ""
    for m, met in st.session_state.results.items():
        if met['accuracy'] > best_acc:
            best_acc = met['accuracy']
            best_m = m
    return best_m, best_acc

best_model_name, best_accuracy = get_best_model_details()

# Sidebar Navigation
with st.sidebar:
    st.markdown("### 🌸 Iris Classify Pro")
    st.markdown("An end-to-end Machine Learning Dashboard")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        [
            "Dashboard Overview",
            "Dataset Explorer",
            "Exploratory Data Analysis",
            "Model Training",
            "Model Comparison",
            "Flower Prediction",
            "Project Information"
        ]
    )
    
    st.markdown("---")
    st.markdown("**Status**: Active")
    st.markdown(f"**Best Model**: {best_model_name}")
    st.markdown(f"**Accuracy**: {best_accuracy * 100:.1f}%")
    st.markdown("---")
    st.caption("Developed with Streamlit & Scikit-learn")

# PAGE 1: Dashboard Overview
if page == "Dashboard Overview":
    st.markdown("""
    <div class="hero-section">
        <h1>Iris Flower Species Classifier</h1>
        <p>Interactive machine learning portal for classification and exploratory research of Iris flowers.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.subheader("Key Performance Indicators (KPIs)")
    st.markdown(f"""
    <div class="kpi-container">
        <div class="kpi-card">
            <div class="kpi-title">Dataset Size</div>
            <div class="kpi-value">{df.shape[0]}</div>
            <div class="kpi-desc">Total observations in database</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Features</div>
            <div class="kpi-value">{df.shape[1] - 2}</div>
            <div class="kpi-desc">Physical measurements tracked</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Classes</div>
            <div class="kpi-value">{len(iris.target_names)}</div>
            <div class="kpi-desc">Setosa, Versicolor, Virginica</div>
        </div>
        <div class="kpi-card" style="border-left-color: #10b981;">
            <div class="kpi-title">Best Classifier</div>
            <div class="kpi-value" style="font-size: 1.4rem; padding-top: 5px;">{best_model_name}</div>
            <div class="kpi-desc">Highest accuracy on test set</div>
        </div>
        <div class="kpi-card" style="border-left-color: #10b981;">
            <div class="kpi-title">Best Accuracy</div>
            <div class="kpi-value">{best_accuracy * 100:.1f}%</div>
            <div class="kpi-desc">Accuracy score on test split (20%)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        ### Welcome to Iris Classify Pro
        This application implements a complete machine learning workflow to classify Iris flowers based on their physical dimensions:
        - **Sepal Length**, **Sepal Width**, **Petal Length**, and **Petal Width**.
        
        #### Core Capabilities:
        1. **Explore**: Review raw data, duplicates, null values, and summary statistics.
        2. **Analyze**: Use high-quality, interactive Plotly visualizations to explore relationships and variances.
        3. **Train**: Configure parameters for 4 different machine learning models and retrain in real-time.
        4. **Compare**: View performance summaries (Accuracy, Precision, Recall, F1) to decide the best algorithm.
        5. **Predict**: Enter measurements for a new flower and get immediate classification outputs.
        """)
    with col2:
        # Display small illustration / cards of species
        st.info("💡 **Iris Species Overview**\n\n"
                "- **Setosa**: Characterized by extremely short, narrow petals. Highly separated from other species.\n"
                "- **Versicolor**: Intermediate-sized petals and sepals. Sits between Setosa and Virginica.\n"
                "- **Virginica**: Possesses the longest and widest petals. Marginally overlaps with Versicolor.")

# PAGE 2: Dataset Explorer
elif page == "Dataset Explorer":
    st.title("📂 Dataset Explorer")
    st.markdown("Explore the raw structure, shape, completeness, and distributions of the built-in Iris dataset.")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Data Summary & Diagnostics")
        st.markdown(f"""
        - **Number of Rows**: `{df.shape[0]}`
        - **Number of Columns**: `{df.shape[1]}`
        - **Features (Predictors)**: 
          1. Sepal Length (`cm`)
          2. Sepal Width (`cm`)
          3. Petal Length (`cm`)
          4. Petal Width (`cm`)
        - **Target (Label)**: `species` (encoded as `target` [0, 1, 2])
        - **Target Classes**: `setosa` (0), `versicolor` (1), `virginica` (2)
        """)
        
        # Missing values and Duplicates
        null_count = df.isnull().sum().sum()
        dup_count = df.iloc[:, :4].duplicated().sum()
        
        if null_count == 0:
            st.success("✅ **Null Values Check**: 0 missing values found.")
        else:
            st.warning(f"⚠️ **Null Values Check**: {null_count} missing values found.")
            
        if dup_count == 0:
            st.success("✅ **Duplicate Rows Check**: 0 duplicates found.")
        else:
            st.info(f"ℹ️ **Duplicate Rows Check**: {dup_count} duplicate feature row(s) detected in the dataset (natural variance).")
            
    with col2:
        st.subheader("Raw Data Preview")
        rows_to_show = st.slider("Select number of rows to preview", min_value=5, max_value=150, value=10)
        st.dataframe(df.head(rows_to_show), use_container_width=True)
    
    st.markdown("---")
    st.subheader("Descriptive Statistics")
    st.markdown("Here is the statistical summary of the four physical characteristics of the Iris dataset:")
    st.dataframe(df.iloc[:, :4].describe(), use_container_width=True)

# PAGE 3: Exploratory Data Analysis
elif page == "Exploratory Data Analysis":
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.markdown("Generate and analyze visual representations of feature patterns and distributions.")
    
    eda_tab1, eda_tab2, eda_tab3, eda_tab4 = st.tabs([
        "Scatter Matrix (Pairplot)", 
        "Feature Distributions", 
        "Correlations", 
        "Feature Selection Discussion"
    ])
    
    with eda_tab1:
        st.plotly_chart(plot_pairplot(df), use_container_width=True)
        st.markdown("""
        **Observations**:
        * **Setosa Separation**: The Setosa species (blue points) forms a completely distinct cluster and is easily separable from Versicolor and Virginica along all combinations of dimensions.
        * **Versicolor & Virginica Boundary**: Versicolor (orange) and Virginica (green) exhibit mild overlap, especially in sepal measurements, but show clear decision borders when plotting petal length versus petal width.
        """)
        
    with eda_tab2:
        col_select = st.selectbox("Select Feature to Visualize Distribution", list(df.columns[:4]))
        
        col_fig1, col_fig2 = st.columns(2)
        with col_fig1:
            st.plotly_chart(plot_histograms(df, col_select), use_container_width=True)
        with col_fig2:
            plot_type = st.radio("Select Plot Type", ["Box Plot", "Violin Plot"])
            if plot_type == "Box Plot":
                st.plotly_chart(plot_box_plots(df), use_container_width=True)
            else:
                st.plotly_chart(plot_violin_plots(df), use_container_width=True)
                
        st.markdown(f"""
        **Observations for {col_select}**:
        * The distribution plots verify the range variations across classes.
        * Sepal width has significant overlap between all species, making it a weaker single predictor.
        * Petal length and petal width showcase substantial class-based boundaries, highlighting their high discriminative capability.
        """)
        
    with eda_tab3:
        col_heat, col_notes = st.columns([3, 2])
        with col_heat:
            st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)
        with col_notes:
            st.markdown("""
            ### Correlation Insights
            
            - **Petal Length vs. Petal Width**: Strong positive correlation (**0.963**). Flower petals grow proportionally in both length and width.
            - **Petal Length vs. Sepal Length**: High positive correlation (**0.872**).
            - **Petal Width vs. Sepal Length**: High positive correlation (**0.818**).
            - **Sepal Width vs. Other Features**: Negative or weak correlations. Specifically, Sepal Width is negatively correlated with Sepal Length (-0.118), Petal Length (-0.428), and Petal Width (-0.366).
            
            **Implication**: The strong correlations indicate that petal measurements contain highly redundant but extremely powerful predictive properties.
            """)
            
    with eda_tab4:
        st.markdown("""
        ### Feature Selection Discussion
        
        #### 1. Most Discriminative Features
        The exploratory analysis reveals that **Petal Length** and **Petal Width** are the most discriminative features.
        - Setosa has short (1.0–1.9 cm) and thin (0.1–0.6 cm) petals.
        - Versicolor has medium (3.0–5.1 cm) and moderate (1.0–1.8 cm) petals.
        - Virginica has long (4.5–6.9 cm) and wide (1.4–2.5 cm) petals.
        Because these distributions have almost no overlap between Setosa and other species, and minimal overlap between Versicolor and Virginica, any algorithm utilizing petal size will achieve high accuracy.
        
        #### 2. Least Useful Features
        **Sepal Width** is the least useful feature for classification. If we observe the overlapping box plots and histograms, all three species show sepal widths centered between 2.5 and 3.5 cm. This makes it challenging to establish decision boundaries based on sepal width alone.
        
        #### 3. Why Petal Measurements are Better Predictors than Sepal Measurements
        From an evolutionary and ecological perspective, flower petals are highly specialized structures for attracting specific pollinators, leading to greater evolutionary divergence (and cleaner separation in data) across different species. Sepals, which protect the flower bud before it opens, are structurally more conservative and show less species-specific dimensional variation, resulting in larger data overlap.
        """)

# PAGE 4: Model Training
elif page == "Model Training":
    st.title("⚙️ Model Training & Hyperparameter Tuning")
    st.markdown("Select a classifier, customize hyperparameters, retrain, and evaluate its isolated performance.")
    
    model_to_train = st.selectbox(
        "Choose Model to Train", 
        ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree", "Random Forest"]
    )
    
    st.subheader(f"Configure {model_to_train}")
    
    # Render sliders based on selection
    params = {}
    if model_to_train == "Logistic Regression":
        params['C'] = st.slider("Regularization Strength (C)", 0.01, 10.0, st.session_state.hyperparams["Logistic Regression"]["C"], 0.05)
        params['max_iter'] = st.slider("Max Iterations", 50, 500, st.session_state.hyperparams["Logistic Regression"]["max_iter"], 50)
    elif model_to_train == "K-Nearest Neighbors":
        params['n_neighbors'] = st.slider("Number of Neighbors (K)", 1, 15, st.session_state.hyperparams["K-Nearest Neighbors"]["n_neighbors"], 1)
        params['weights'] = st.selectbox("Weight Function", ["uniform", "distance"], index=0 if st.session_state.hyperparams["K-Nearest Neighbors"]["weights"] == "uniform" else 1)
    elif model_to_train == "Decision Tree":
        max_d = st.session_state.hyperparams["Decision Tree"]["max_depth"]
        params['max_depth'] = st.slider("Max Depth", 1, 10, int(max_d) if max_d else 4, 1)
        params['criterion'] = st.selectbox("Splitting Criterion", ["gini", "entropy"], index=0 if st.session_state.hyperparams["Decision Tree"]["criterion"] == "gini" else 1)
    elif model_to_train == "Random Forest":
        params['n_estimators'] = st.slider("Number of Estimators", 10, 200, st.session_state.hyperparams["Random Forest"]["n_estimators"], 10)
        max_d_rf = st.session_state.hyperparams["Random Forest"]["max_depth"]
        params['max_depth'] = st.slider("Max Depth", 1, 10, int(max_d_rf) if max_d_rf else 4, 1)

    if st.button("🚀 Train & Save Model"):
        # Training progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i in range(1, 101, 20):
            time.sleep(0.05)
            progress_bar.progress(i)
            status_text.text(f"Training in progress... {i}%")
            
        # Update session hyperparameters and train
        st.session_state.hyperparams[model_to_train] = params
        model = train_model(model_to_train, X_train, y_train, **params)
        metrics = evaluate_model(model, X_test, y_test, list(iris.target_names))
        
        st.session_state.models[model_to_train] = model
        st.session_state.results[model_to_train] = metrics
        
        progress_bar.progress(100)
        status_text.text("Training Completed! Model cached.")
        st.success(f"Successfully trained {model_to_train} and updated the dashboard metrics!")
        
    # Display individual model metrics
    st.markdown("---")
    st.subheader(f"Performance Metrics: {model_to_train}")
    
    current_metrics = st.session_state.results[model_to_train]
    
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Accuracy", f"{current_metrics['accuracy'] * 100:.1f}%")
    col_m2.metric("Precision (Macro)", f"{current_metrics['precision'] * 100:.1f}%")
    col_m3.metric("Recall (Macro)", f"{current_metrics['recall'] * 100:.1f}%")
    col_m4.metric("F1 Score (Macro)", f"{current_metrics['f1'] * 100:.1f}%")
    
    col_chart, col_rep = st.columns([1, 1])
    with col_chart:
        st.plotly_chart(plot_confusion_matrix_heatmap(current_metrics['confusion_matrix'], iris.target_names), use_container_width=True)
    with col_rep:
        st.markdown("**Classification Report**")
        report_df = pd.DataFrame(current_metrics['classification_report_dict']).transpose()
        st.dataframe(report_df.style.format(precision=3), use_container_width=True)
        
    # Feature Importance Chart if applicable
    feat_fig = plot_feature_importance_chart(st.session_state.models[model_to_train], iris.feature_names)
    if feat_fig:
        st.markdown("---")
        st.plotly_chart(feat_fig, use_container_width=True)

# PAGE 5: Model Comparison
elif page == "Model Comparison":
    st.title("🏆 Model Comparison & Evaluation")
    st.markdown("Compare the performance metrics across all trained classifiers to determine the best model.")
    
    # Construct results DataFrame
    results_list = []
    for model_name, metrics in st.session_state.results.items():
        results_list.append({
            "Model": model_name,
            "Accuracy": metrics['accuracy'],
            "Precision": metrics['precision'],
            "Recall": metrics['recall'],
            "F1 Score": metrics['f1']
        })
    comparison_df = pd.DataFrame(results_list)
    
    st.subheader("Performance Comparison Table")
    
    # Highlight highest accuracy
    def highlight_max(s):
        is_max = s == s.max()
        return ['background-color: #10b981; color: white' if v else '' for v in is_max]
    
    formatted_df = comparison_df.style.format({
        "Accuracy": "{:.3f}",
        "Precision": "{:.3f}",
        "Recall": "{:.3f}",
        "F1 Score": "{:.3f}"
    }).apply(highlight_max, subset=["Accuracy", "Precision", "Recall", "F1 Score"])
    
    st.dataframe(formatted_df, use_container_width=True)
    
    st.plotly_chart(plot_model_comparison_bar(comparison_df), use_container_width=True)
    
    # Best model highlight card
    st.markdown("---")
    st.markdown(f"""
    <div class="result-card virginica-card">
        <h3 style="margin: 0; color: #15803d;">🏆 Best Model: {best_model_name}</h3>
        <p style="margin: 5px 0 0 0; font-size: 1.1rem; color: #166534;">
            Achieved an Accuracy of <strong>{best_accuracy * 100:.1f}%</strong> on the validation test set.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ### Why did it perform better?
    
    1. **Logistic Regression** and **KNN** often achieve very high accuracy (96.7% - 100%) on this dataset because the boundaries between Setosa and other classes are linearly separable.
    2. **K-Nearest Neighbors (KNN)** is exceptionally strong here due to the highly clustered spatial nature of the data points; since data points of the same species lie very close together, distance-based classification fits naturally.
    3. **Random Forest** creates an ensemble of decision trees using bagging (bootstrap aggregation). This minimizes individual variance, prevents overfitting, and handles minor boundary overlaps between Versicolor and Virginica effectively, making it robust against minor test set perturbations.
    """)

# PAGE 6: Flower Prediction
elif page == "Flower Prediction":
    st.title("🔮 Flower Species Prediction Module")
    st.markdown("Provide physical dimensions to classify a new Iris flower instance and save the prediction details.")
    
    # Check model selection
    pred_model_name = st.selectbox(
        "Select Classification Model to Use", 
        list(st.session_state.models.keys()), 
        index=list(st.session_state.models.keys()).index(best_model_name)
    )
    
    selected_model = st.session_state.models[pred_model_name]
    
    col_input, col_pred = st.columns([1, 1])
    
    with col_input:
        st.subheader("Input Physical Measurements")
        
        # User sliders
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1, help="Length of the sepal in centimeters.")
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1, help="Width of the sepal in centimeters.")
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.35, 0.1, help="Length of the petal in centimeters.")
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1, help="Width of the petal in centimeters.")
        
        predict_clicked = st.button("🔮 Classify Flower", type="primary")
        
    with col_pred:
        st.subheader("Prediction Output")
        
        if predict_clicked:
            # Format inputs for model
            sample_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            prediction_idx = selected_model.predict(sample_features)[0]
            pred_species = iris.target_names[prediction_idx]
            
            # Probability calculation
            if hasattr(selected_model, "predict_proba"):
                probabilities = selected_model.predict_proba(sample_features)[0]
                confidence = probabilities[prediction_idx]
            else:
                probabilities = None
                confidence = 1.0 # default for models without probability estimation (e.g. some settings)
                
            # Layout the custom result card depending on species
            card_class = "setosa-card" if pred_species == "setosa" else "versicolor-card" if pred_species == "versicolor" else "virginica-card"
            emoji = "🔵" if pred_species == "setosa" else "🟠" if pred_species == "versicolor" else "🟢"
            
            st.markdown(f"""
            <div class="result-card {card_class}">
                <div class="result-species">{emoji} Iris {pred_species.capitalize()}</div>
                <div class="result-confidence">Prediction Confidence: <strong>{confidence * 100:.2f}%</strong></div>
                <div style="font-size: 0.85rem; margin-top: 10px;">Classifier: {pred_model_name}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Gauge or probability levels
            if probabilities is not None:
                st.write("**Class Probability Distribution:**")
                for idx, name in enumerate(iris.target_names):
                    prob_val = probabilities[idx]
                    st.write(f"{name.capitalize()}: {prob_val * 100:.1f}%")
                    st.progress(float(prob_val))
            
            # Save to prediction log
            new_pred_log = {
                "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Sepal Length (cm)": sepal_length,
                "Sepal Width (cm)": sepal_width,
                "Petal Length (cm)": petal_length,
                "Petal Width (cm)": petal_width,
                "Selected Model": pred_model_name,
                "Predicted Species": pred_species.capitalize(),
                "Confidence": f"{confidence * 100:.1f}%"
            }
            st.session_state.prediction_history.append(new_pred_log)
            st.success("Prediction recorded in session log.")
        else:
            st.info("Adjust the dimensions on the left and click 'Classify Flower' to execute prediction.")
            
    # Session Log Section
    st.markdown("---")
    st.subheader("Prediction History Log")
    if len(st.session_state.prediction_history) > 0:
        history_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history_df, use_container_width=True)
        
        col_dl, col_clear = st.columns([1, 4])
        with col_dl:
            csv_data = history_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download History as CSV",
                data=csv_data,
                file_name=f"iris_predictions_history_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        with col_clear:
            if st.button("🗑️ Clear History"):
                st.session_state.prediction_history = []
                st.rerun()
    else:
        st.caption("No predictions generated yet in this session.")

# PAGE 7: Project Information
elif page == "Project Information":
    st.title("ℹ️ Project Information & Background")
    
    st.markdown("""
    ### About the Iris Dataset
    The **Iris flower dataset** is a multivariate dataset introduced by the British statistician and biologist **Ronald Fisher** in his 1936 paper *The use of multiple measurements in taxonomic problems*. It is sometimes called **Edgar Anderson's Iris data** because Anderson collected the data to quantify the morphologic variation of Iris flowers of three related species.
    
    Three species are detailed in the dataset:
    - *Iris setosa*
    - *Iris versicolor*
    - *Iris virginica*
    
    ### Understanding Classification Metrics
    
    1. **Accuracy**:
       The ratio of correctly predicted instances to total instances:
       $$\\text{Accuracy} = \\frac{TP + TN}{TP + TN + FP + FN}$$
       *Best suited when target classes are well-balanced.*
       
    2. **Precision**:
       The ratio of correctly predicted positive observations to total predicted positive observations:
       $$\\text{Precision} = \\frac{TP}{TP + FP}$$
       *Focuses on minimizing False Positives.*
       
    3. **Recall (Sensitivity)**:
       The ratio of correctly predicted positive observations to all actual positive observations:
       $$\\text{Recall} = \\frac{TP}{TP + FN}$$
       *Focuses on minimizing False Negatives.*
       
    4. **F1 Score**:
       The harmonic mean of Precision and Recall, balancing both:
       $$\\text{F1 Score} = 2 \\times \\frac{\\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}$$
       
    ### Future Improvements
    - **Cross-Validation**: Incorporate $k$-fold cross-validation to provide a more generalizable model evaluation score.
    - **Advanced Models**: Implement Support Vector Machines (SVM) and multi-layer perceptrons (neural networks).
    - **API Endpoint**: Expose prediction endpoints via FastAPI.
    - **Explainability**: Integrate SHAP (SHapley Additive exPlanations) or LIME for visual decision-path debugging.
    """)
