import os
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from automl import AutoMLPipeline

# -----------------------------------------------------------------------------
# Page Configuration (Must be the first Streamlit command)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AutoML Framework Enterprise",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Custom Styling
# -----------------------------------------------------------------------------
# Strict constraint: No emojis allowed in the UI text
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #1E293B;
        padding-bottom: 1rem;
        border-bottom: 2px solid #E2E8F0;
        margin-bottom: 2rem;
    }
    .sub-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #334155;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def get_existing_reports(output_dir="outputs"):
    """Fetch all HTML reports currently in the outputs directory."""
    path = Path(output_dir)
    if not path.exists():
        return []
    reports = [f.name for f in path.glob("*.html")]
    return sorted(reports)

def render_html_report(filepath):
    """Render an HTML string inside a Streamlit iframe."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            html_data = f.read()
        components.html(html_data, height=750, scrolling=True)
    except Exception as e:
        st.error(f"Failed to load report: {str(e)}")

# -----------------------------------------------------------------------------
# State Management Initialization
# -----------------------------------------------------------------------------
if 'trained_pipeline' not in st.session_state:
    st.session_state['trained_pipeline'] = None
if 'custom_report_path' not in st.session_state:
    st.session_state['custom_report_path'] = None
if 'active_view' not in st.session_state:
    st.session_state['active_view'] = "Homepage"

def change_view(new_view):
    st.session_state['active_view'] = new_view

# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
st.sidebar.title("Navigation")
view = st.sidebar.radio(
    "Select View",
    options=["Homepage", "Benchmark Reports", "Custom AutoML Pipeline"],
    key="active_view"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**AutoML Engine v1.0**")
st.sidebar.markdown("Enterprise automated tabular modeling.")

# -----------------------------------------------------------------------------
# View: Homepage
# -----------------------------------------------------------------------------
if view == "Homepage":
    st.markdown('<div class="main-title">AutoML Framework Enterprise</div>', unsafe_allow_html=True)
    
    # Read the README file to display the detailed project description, references, and changes
    readme_path = Path("README.md")
    if readme_path.exists():
        st.markdown(readme_path.read_text(encoding="utf-8"))
    else:
        st.write("Detailed project description and references will appear here.")
    
    st.markdown("---")
    st.markdown("### Ready to see it in action?")
    st.button(
        "See demo for famous datasets", 
        type="primary", 
        on_click=change_view, 
        args=("Benchmark Reports",)
    )

# -----------------------------------------------------------------------------
# View A: Benchmark Reports
# -----------------------------------------------------------------------------
elif view == "Benchmark Reports":
    st.markdown('<div class="main-title">Benchmark Reports Analysis</div>', unsafe_allow_html=True)
    st.write("Review the pre-generated evaluation dashboards for standard benchmark datasets.")
    
    DEMO_REPORTS = {
        "Titanic Survival (Binary Classification)": "titanic_report.html",
        "Iris Species (Multi-class Classification)": "iris_report.html",
        "California Housing (Regression)": "cali_report.html"
    }
    
    all_reports = get_existing_reports("outputs")
    
    if not all_reports:
        st.info("No benchmark reports found in the outputs directory. Please run the pipeline first.")
    else:
        # Check which demo reports actually exist on disk
        available_demos = {k: v for k, v in DEMO_REPORTS.items() if v in all_reports}
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown('<div class="sub-title">Official Demo Datasets</div>', unsafe_allow_html=True)
            if available_demos:
                selected_demo_name = st.selectbox(
                    "Select a Demo Dataset Report:",
                    options=["-- Select --"] + list(available_demos.keys())
                )
            else:
                st.warning("No official demo reports generated yet. Run the demo notebook!")
                selected_demo_name = "-- Select --"
                
        with col2:
            st.markdown('<div class="sub-title">Custom Reports</div>', unsafe_allow_html=True)
            # Find reports that are NOT in the official demo list
            custom_reports = [r for r in all_reports if r not in DEMO_REPORTS.values()]
            if custom_reports:
                selected_custom = st.selectbox(
                    "Or view a custom pipeline report:",
                    options=["-- None --"] + custom_reports
                )
            else:
                st.info("No custom reports found.")
                selected_custom = "-- None --"
        
        # Render Logic
        if selected_demo_name != "-- Select --":
            filename = available_demos[selected_demo_name]
            st.markdown(f"### Viewing: {selected_demo_name}")
            render_html_report(os.path.join("outputs", filename))
            
        elif selected_custom != "-- None --":
            st.markdown(f"### Viewing Custom Report: {selected_custom}")
            render_html_report(os.path.join("outputs", selected_custom))

# -----------------------------------------------------------------------------
# View B: Custom AutoML Pipeline
# -----------------------------------------------------------------------------
elif view == "Custom AutoML Pipeline":
    st.markdown('<div class="main-title">Custom AutoML Pipeline</div>', unsafe_allow_html=True)
    st.write("Upload a raw CSV dataset to automatically clean, engineer features, and train an optimized model ensemble.")
    
    uploaded_file = st.file_uploader("Upload CSV Data", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Read first few rows to get columns for the target selector
            df_preview = pd.read_csv(uploaded_file, nrows=5)
            columns = df_preview.columns.tolist()
            
            st.markdown('<div class="sub-title">Pipeline Configuration</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                target_col = st.selectbox("Select Target Variable", options=columns)
                task_type = st.selectbox("Task Type", options=["auto", "binary_classification", "multiclass_classification", "regression"])
            with col2:
                n_trials = st.slider("HPO Trials", min_value=5, max_value=50, value=15, step=5)
                n_cv = st.slider("Cross-Validation Folds", min_value=3, max_value=10, value=3, step=1)
            
            if st.button("Initialize and Run Pipeline", type="primary"):
                # Reset previous state
                st.session_state['trained_pipeline'] = None
                st.session_state['custom_report_path'] = None
                
                # Rewind file pointer
                uploaded_file.seek(0)
                
                # We need to save the uploaded file temporarily because out-of-core ingestion
                # might prefer a file path or we can just pass the dataframe for smaller datasets.
                # To be safe and support out-of-core, we save it.
                os.makedirs("tmp_uploads", exist_ok=True)
                temp_path = os.path.join("tmp_uploads", uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                pipeline = AutoMLPipeline(
                    target=target_col,
                    task_type=task_type,
                    n_trials=n_trials,
                    n_cv=n_cv,
                    output_dir="outputs",
                    verbose=False,
                    random_state=42
                )
                
                # Run the pipeline with a spinner
                with st.status("Executing Autonomous Pipeline...", expanded=True) as status:
                    try:
                        st.write("1/5: Running AutoEDA...")
                        st.write("2/5: Cleaning Data...")
                        st.write("3/5: Engineering Features...")
                        st.write("4/5: Bayesian Optimization (Successive Halving)...")
                        
                        # Note: The prints inside fit() won't show natively in Streamlit unless redirected, 
                        # but the status block provides UI feedback.
                        pipeline.fit(temp_path, report=False)
                        
                        st.write("5/5: Generating Output Report...")
                        report_name = f"custom_report_{uploaded_file.name}.html"
                        pipeline.generate_report(filename=report_name)
                        
                        st.session_state['trained_pipeline'] = pipeline
                        st.session_state['custom_report_path'] = os.path.join("outputs", report_name)
                        
                        status.update(label="Pipeline Execution Complete!", state="complete", expanded=False)
                    except Exception as e:
                        status.update(label=f"Pipeline Failed: {str(e)}", state="error", expanded=True)
        
        except Exception as e:
            st.error(f"Failed to read CSV: {str(e)}")

    # -------------------------------------------------------------------------
    # Render Output from Session State
    # -------------------------------------------------------------------------
    if st.session_state.get('custom_report_path'):
        st.markdown('<div class="sub-title">Pipeline Results</div>', unsafe_allow_html=True)
        st.success("Model successfully trained. Review the comprehensive report below.")
        render_html_report(st.session_state['custom_report_path'])
