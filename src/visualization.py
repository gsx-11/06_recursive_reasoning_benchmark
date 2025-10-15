"""
Visualization Tools

Creates plots and charts for benchmark results:
- Accuracy vs recursion depth
- Model comparison charts
- Token efficiency plots
- Convergence analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class BenchmarkVisualizer:
    """Visualization tools for benchmark results."""
    
    def __init__(self, analyzer):
        """
        Initialize visualizer.
        
        Args:
            analyzer: BenchmarkAnalyzer instance
        """
        self.analyzer = analyzer
        self.df = analyzer.df
    
    def plot_accuracy_vs_depth(
        self,
        models: Optional[List[str]] = None,
        dataset: str = "arc_agi",
        save_path: Optional[str] = None,
        interactive: bool = False
    ):
        """
        Plot accuracy vs recursion depth for models.
        
        Args:
            models: List of model names (None = all)
            dataset: Dataset name
            save_path: Path to save figure
            interactive: Use plotly (True) vs matplotlib (False)
        """
        if models is None:
            models = self.df["model"].unique().tolist()
        
        subset = self.df[
            (self.df["model"].isin(models)) & 
            (self.df["dataset"] == dataset)
        ]
        
        if interactive:
            fig = go.Figure()
            
            for model in models:
                model_data = subset[subset["model"] == model]
                fig.add_trace(go.Scatter(
                    x=model_data["depth"],
                    y=model_data["accuracy"] * 100,
                    mode='lines+markers',
                    name=model,
                    line=dict(width=2),
                    marker=dict(size=8)
                ))
            
            fig.update_layout(
                title=f"Accuracy vs Recursion Depth ({dataset.upper()})",
                xaxis_title="Recursion Depth",
                yaxis_title="Accuracy (%)",
                hovermode='x unified',
                template="plotly_white"
            )
            
            if save_path:
                fig.write_html(save_path)
            else:
                fig.show()
        else:
            plt.figure(figsize=(10, 6))
            
            for model in models:
                model_data = subset[subset["model"] == model]
                plt.plot(
                    model_data["depth"],
                    model_data["accuracy"] * 100,
                    marker='o',
                    label=model,
                    linewidth=2,
                    markersize=8
                )
            
            plt.xlabel("Recursion Depth", fontsize=12)
            plt.ylabel("Accuracy (%)", fontsize=12)
            plt.title(f"Accuracy vs Recursion Depth ({dataset.upper()})", fontsize=14)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()
            else:
                plt.show()
    
    def plot_improvement_heatmap(
        self,
        dataset: str = "arc_agi",
        save_path: Optional[str] = None
    ):
        """
        Plot heatmap of accuracy improvements.
        
        Args:
            dataset: Dataset name
            save_path: Path to save figure
        """
        subset = self.df[self.df["dataset"] == dataset]
        
        # Pivot table
        pivot = subset.pivot(
            index="model",
            columns="depth",
            values="accuracy"
        )
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(
            pivot * 100,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            cbar_kws={'label': 'Accuracy (%)'}
        )
        
        plt.title(f"Accuracy Heatmap ({dataset.upper()})", fontsize=14)
        plt.xlabel("Recursion Depth", fontsize=12)
        plt.ylabel("Model", fontsize=12)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_token_efficiency(
        self,
        models: Optional[List[str]] = None,
        dataset: str = "arc_agi",
        save_path: Optional[str] = None
    ):
        """
        Plot token efficiency (accuracy per token).
        
        Args:
            models: List of model names
            dataset: Dataset name
            save_path: Path to save figure
        """
        if "avg_tokens_per_task" not in self.df.columns:
            logger.warning("Token data not available")
            return
        
        if models is None:
            models = self.df["model"].unique().tolist()
        
        subset = self.df[
            (self.df["model"].isin(models)) & 
            (self.df["dataset"] == dataset)
        ]
        
        fig = go.Figure()
        
        for model in models:
            model_data = subset[subset["model"] == model]
            token_efficiency = (
                model_data["accuracy"] / model_data["avg_tokens_per_task"] * 1000
            )
            
            fig.add_trace(go.Bar(
                x=model_data["depth"],
                y=token_efficiency,
                name=model
            ))
        
        fig.update_layout(
            title=f"Token Efficiency ({dataset.upper()})",
            xaxis_title="Recursion Depth",
            yaxis_title="Accuracy per 1000 Tokens",
            barmode='group',
            template="plotly_white"
        )
        
        if save_path:
            fig.write_html(save_path)
        else:
            fig.show()
    
    def plot_model_comparison(
        self,
        depth: int,
        dataset: str = "arc_agi",
        save_path: Optional[str] = None
    ):
        """
        Plot model comparison at fixed depth.
        
        Args:
            depth: Recursion depth
            dataset: Dataset name
            save_path: Path to save figure
        """
        subset = self.df[
            (self.df["depth"] == depth) & 
            (self.df["dataset"] == dataset)
        ].sort_values("accuracy", ascending=True)
        
        plt.figure(figsize=(10, 6))
        plt.barh(subset["model"], subset["accuracy"] * 100, color='skyblue')
        plt.xlabel("Accuracy (%)", fontsize=12)
        plt.title(f"Model Comparison (depth={depth}, {dataset.upper()})", fontsize=14)
        plt.grid(axis='x', alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def create_dashboard_plots(self, output_dir: str):
        """
        Create all plots for dashboard.
        
        Args:
            output_dir: Directory to save plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        datasets = self.df["dataset"].unique()
        
        for dataset in datasets:
            # Accuracy vs depth
            self.plot_accuracy_vs_depth(
                dataset=dataset,
                save_path=str(output_path / f"accuracy_vs_depth_{dataset}.html"),
                interactive=True
            )
            
            # Heatmap
            self.plot_improvement_heatmap(
                dataset=dataset,
                save_path=str(output_path / f"heatmap_{dataset}.png")
            )
            
            # Model comparison at depth=3
            if len(self.df[self.df["depth"] == 3]) > 0:
                self.plot_model_comparison(
                    depth=3,
                    dataset=dataset,
                    save_path=str(output_path / f"comparison_depth3_{dataset}.png")
                )
        
        logger.info(f"Dashboard plots saved to {output_dir}")


# Standalone plotting functions

def plot_paper_comparison(
    our_results: Dict[str, float],
    paper_results: Dict[str, float],
    save_path: Optional[str] = None
):
    """
    Compare our results against paper results.
    
    Args:
        our_results: Dict of {model: accuracy}
        paper_results: Dict of {paper_model: accuracy}
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Our results
    models = list(our_results.keys())
    accuracies = [our_results[m] * 100 for m in models]
    
    ax1.barh(models, accuracies, color='steelblue')
    ax1.set_xlabel("Accuracy (%)", fontsize=12)
    ax1.set_title("Our Implementation", fontsize=14)
    ax1.grid(axis='x', alpha=0.3)
    
    # Paper results
    paper_models = list(paper_results.keys())
    paper_accs = [paper_results[m] * 100 for m in paper_models]
    
    ax2.barh(paper_models, paper_accs, color='coral')
    ax2.set_xlabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Paper Results (TRM)", fontsize=14)
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


