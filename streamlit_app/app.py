"""
Streamlit Dashboard for Recursive Reasoning Benchmark

Interactive visualization of:
- Model performance
- Recursion depth analysis
- Token efficiency
- Experiment logs
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
import yaml
import json
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.analysis import BenchmarkAnalyzer, load_results_from_mongodb, load_results_from_file
from src.visualization import BenchmarkVisualizer

# Page config
st.set_page_config(
    page_title="Recursive Reasoning Benchmark",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🧠 Recursive Reasoning Benchmark Dashboard")
st.markdown("*Evaluating tiny models with recursive self-reflection*")

# Sidebar
st.sidebar.header("⚙️ Configuration")

# Load config
config_path = Path(__file__).parent.parent / "config" / "settings.yaml"
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

# Data source selection
data_source = st.sidebar.radio(
    "Data Source",
    ["MongoDB", "JSON File"]
)

# Load results
@st.cache_data(ttl=30)
def load_results(source: str):
    """Load results from selected source."""
    if source == "MongoDB":
        mongodb_config = config.get('mongodb', {})
        uri = mongodb_config.get('uri', 'mongodb://localhost:27017')
        database = mongodb_config.get('database', 'recursive_reasoning')
        collection = mongodb_config.get('collections', {}).get('experiments', 'experiments')
        
        try:
            results = load_results_from_mongodb(uri, database, collection)
            if results:
                return results
            else:
                st.sidebar.warning("No results found in MongoDB")
                return []
        except Exception as e:
            st.sidebar.error(f"MongoDB error: {e}")
            return []
    else:
        # JSON file
        results_dir = Path(__file__).parent.parent / "experiments" / "results"
        if results_dir.exists():
            json_files = list(results_dir.glob("*.json"))
            if json_files:
                latest_file = max(json_files, key=lambda p: p.stat().st_mtime)
                try:
                    results = load_results_from_file(str(latest_file))
                    st.sidebar.success(f"Loaded: {latest_file.name}")
                    return results
                except Exception as e:
                    st.sidebar.error(f"Error loading file: {e}")
                    return []
        st.sidebar.warning("No JSON files found")
        return []

results = load_results(data_source)

if not results:
    st.warning("⚠️ No benchmark results found. Run a benchmark first!")
    st.code("""
# Run benchmark
python src/benchmark.py --model phi3 --dataset arc_agi --depth 3

# Or run full benchmark
python src/benchmark.py --all --depths 1,2,3,4,5
    """, language="bash")
    st.stop()

# Create analyzer
analyzer = BenchmarkAnalyzer(results)
visualizer = BenchmarkVisualizer(analyzer)

# Sidebar filters
st.sidebar.header("🔍 Filters")

available_models = analyzer.df["model"].unique().tolist()
selected_models = st.sidebar.multiselect(
    "Models",
    available_models,
    default=available_models
)

available_datasets = analyzer.df["dataset"].unique().tolist()
selected_dataset = st.sidebar.selectbox(
    "Dataset",
    available_datasets
)

# Main content
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview", 
    "📈 Depth Analysis", 
    "🔬 Model Comparison",
    "📋 Experiment Logs"
])

# Tab 1: Overview
with tab1:
    st.header("Benchmark Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Experiments",
            len(results)
        )
    
    with col2:
        st.metric(
            "Models Evaluated",
            len(available_models)
        )
    
    with col3:
        max_accuracy = analyzer.df["accuracy"].max()
        st.metric(
            "Best Accuracy",
            f"{max_accuracy:.1%}"
        )
    
    with col4:
        total_tasks = analyzer.df["num_tasks"].sum()
        st.metric(
            "Total Tasks",
            f"{total_tasks:,}"
        )
    
    st.markdown("---")
    
    # Summary table
    st.subheader("Summary Statistics")
    summary_df = analyzer.get_summary_table()
    
    # Format for display
    display_df = summary_df.copy()
    display_df["avg_accuracy"] = display_df["avg_accuracy"].apply(lambda x: f"{x:.1%}")
    display_df["max_accuracy"] = display_df["max_accuracy"].apply(lambda x: f"{x:.1%}")
    display_df["std_accuracy"] = display_df["std_accuracy"].apply(lambda x: f"{x:.3f}")
    display_df["avg_time_s"] = display_df["avg_time_s"].apply(lambda x: f"{x:.1f}s")
    
    st.dataframe(display_df, use_container_width=True)

# Tab 2: Depth Analysis
with tab2:
    st.header("Recursion Depth Analysis")
    
    st.markdown(f"**Dataset:** {selected_dataset.upper()}")
    
    # Filter data
    filtered_df = analyzer.df[
        (analyzer.df["model"].isin(selected_models)) &
        (analyzer.df["dataset"] == selected_dataset)
    ]
    
    if filtered_df.empty:
        st.warning("No data available for selected filters")
    else:
        # Accuracy vs Depth plot
        fig = go.Figure()
        
        for model in selected_models:
            model_data = filtered_df[filtered_df["model"] == model].sort_values("depth")
            
            fig.add_trace(go.Scatter(
                x=model_data["depth"],
                y=model_data["accuracy"] * 100,
                mode='lines+markers',
                name=model,
                line=dict(width=3),
                marker=dict(size=10),
                hovertemplate=(
                    f"<b>{model}</b><br>" +
                    "Depth: %{x}<br>" +
                    "Accuracy: %{y:.2f}%<br>" +
                    "<extra></extra>"
                )
            ))
        
        fig.update_layout(
            title="Accuracy vs Recursion Depth",
            xaxis_title="Recursion Depth",
            yaxis_title="Accuracy (%)",
            hovermode='x unified',
            template="plotly_white",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Improvement per step
        st.subheader("Accuracy Improvement per Step")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Table
            improvement_data = []
            for model in selected_models:
                improvements = analyzer.compute_improvement_per_step(model, selected_dataset)
                if not improvements.empty:
                    for _, row in improvements.iterrows():
                        improvement_data.append({
                            "Model": model,
                            "Depth": int(row["depth"]),
                            "Improvement": row["improvement"]
                        })
            
            if improvement_data:
                improvement_df = pd.DataFrame(improvement_data)
                improvement_df["Improvement"] = improvement_df["Improvement"].apply(
                    lambda x: f"{x:+.2%}"
                )
                st.dataframe(improvement_df, use_container_width=True)
        
        with col2:
            # Plot
            if improvement_data:
                improvement_plot_df = pd.DataFrame([
                    {
                        "Model": d["Model"],
                        "Depth": d["Depth"],
                        "Improvement": float(d["Improvement"].strip('%+')) / 100
                    }
                    for d in improvement_data
                ])
                
                fig2 = px.bar(
                    improvement_plot_df,
                    x="Depth",
                    y="Improvement",
                    color="Model",
                    barmode="group",
                    title="Δ Accuracy per Depth"
                )
                fig2.update_yaxes(tickformat=".1%")
                st.plotly_chart(fig2, use_container_width=True)

# Tab 3: Model Comparison
with tab3:
    st.header("Model Comparison")
    
    depth_selector = st.slider(
        "Select Recursion Depth",
        min_value=int(analyzer.df["depth"].min()),
        max_value=int(analyzer.df["depth"].max()),
        value=3
    )
    
    comparison_df = analyzer.compare_models(selected_dataset, depth_selector)
    
    if comparison_df.empty:
        st.warning("No data for selected depth")
    else:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader(f"Results (Depth={depth_selector})")
            display_comparison = comparison_df.copy()
            display_comparison["accuracy"] = display_comparison["accuracy"].apply(lambda x: f"{x:.2%}")
            display_comparison["elapsed_time_s"] = display_comparison["elapsed_time_s"].apply(lambda x: f"{x:.1f}s")
            st.dataframe(display_comparison, use_container_width=True)
        
        with col2:
            fig = go.Figure(data=[
                go.Bar(
                    x=comparison_df["model"],
                    y=comparison_df["accuracy"] * 100,
                    marker_color='steelblue'
                )
            ])
            
            fig.update_layout(
                title=f"Accuracy Comparison (Depth={depth_selector})",
                xaxis_title="Model",
                yaxis_title="Accuracy (%)",
                template="plotly_white",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

# Tab 4: Experiment Logs
with tab4:
    st.header("Experiment Logs")
    
    # Display individual experiments
    st.subheader("Recent Experiments")
    
    # Create detailed log DataFrame
    log_data = []
    for result in results[:50]:  # Last 50 experiments
        log_data.append({
            "Timestamp": datetime.fromtimestamp(result.get("timestamp", 0)).strftime("%Y-%m-%d %H:%M:%S"),
            "Model": result.get("model", "unknown"),
            "Dataset": result.get("dataset", "unknown"),
            "Depth": result.get("depth", 0),
            "Accuracy": f"{result.get('metrics', {}).get('accuracy', 0):.2%}",
            "Tasks": result.get("num_tasks", 0),
            "Time (s)": f"{result.get('elapsed_time_s', 0):.1f}"
        })
    
    logs_df = pd.DataFrame(log_data)
    st.dataframe(logs_df, use_container_width=True)
    
    # Download data
    st.subheader("Export Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        csv = analyzer.df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f"benchmark_results_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    
    with col2:
        json_data = json.dumps(results, indent=2)
        st.download_button(
            label="📥 Download JSON",
            data=json_data,
            file_name=f"benchmark_results_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json"
        )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>Recursive Reasoning Benchmark | Based on <i>"Less is More: Recursive Reasoning with Tiny Networks"</i> (2025)</p>
</div>
""", unsafe_allow_html=True)

# Auto-refresh option
if st.sidebar.checkbox("Auto-refresh (30s)"):
    import time
    time.sleep(30)
    st.rerun()


