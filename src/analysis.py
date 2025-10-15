"""
Analysis Module

Computes metrics and generates insights from benchmark results.
Includes:
- Accuracy vs depth curves
- Token efficiency analysis
- Compute efficiency (FLOP analysis)
- Convergence patterns
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


class BenchmarkAnalyzer:
    """
    Analyzer for benchmark results.
    
    Computes aggregate metrics and generates insights.
    """
    
    def __init__(self, results: List[Dict[str, Any]]):
        """
        Initialize analyzer.
        
        Args:
            results: List of benchmark result dictionaries
        """
        self.results = results
        self.df = self._results_to_dataframe(results)
    
    def _results_to_dataframe(self, results: List[Dict[str, Any]]) -> pd.DataFrame:
        """Convert results to pandas DataFrame for analysis."""
        rows = []
        
        for result in results:
            row = {
                "model": result.get("model", "unknown"),
                "dataset": result.get("dataset", "unknown"),
                "depth": result.get("depth", 0),
                "num_tasks": result.get("num_tasks", 0),
                "elapsed_time_s": result.get("elapsed_time_s", 0),
            }
            
            # Add metrics
            metrics = result.get("metrics", {})
            row.update(metrics)
            
            # Add token and compute metrics if available
            if "traces" in result:
                traces = result["traces"]
                total_tokens = sum(
                    t["trace"]["total_tokens"] 
                    for t in traces 
                    if "trace" in t
                )
                row["total_tokens"] = total_tokens
                row["avg_tokens_per_task"] = total_tokens / len(traces) if traces else 0
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def get_accuracy_vs_depth(self, model: str, dataset: str) -> pd.DataFrame:
        """
        Get accuracy vs depth for a specific model and dataset.
        
        Args:
            model: Model name
            dataset: Dataset name
            
        Returns:
            DataFrame with depth and accuracy columns
        """
        subset = self.df[
            (self.df["model"] == model) & 
            (self.df["dataset"] == dataset)
        ]
        
        return subset[["depth", "accuracy"]].sort_values("depth")
    
    def compute_improvement_per_step(
        self,
        model: str,
        dataset: str
    ) -> pd.DataFrame:
        """
        Compute Δ accuracy per recursion step.
        
        Args:
            model: Model name
            dataset: Dataset name
            
        Returns:
            DataFrame with depth and improvement columns
        """
        acc_vs_depth = self.get_accuracy_vs_depth(model, dataset)
        
        if len(acc_vs_depth) < 2:
            return pd.DataFrame()
        
        acc_vs_depth = acc_vs_depth.sort_values("depth")
        acc_vs_depth["improvement"] = acc_vs_depth["accuracy"].diff()
        
        return acc_vs_depth[["depth", "improvement"]].dropna()
    
    def compute_token_efficiency(self) -> pd.DataFrame:
        """
        Compute token efficiency (accuracy per token).
        
        Returns:
            DataFrame with model, depth, and token_efficiency columns
        """
        if "avg_tokens_per_task" not in self.df.columns:
            logger.warning("Token data not available")
            return pd.DataFrame()
        
        df = self.df.copy()
        df["token_efficiency"] = df["accuracy"] / df["avg_tokens_per_task"]
        
        return df[["model", "dataset", "depth", "token_efficiency"]]
    
    def compute_convergence_stats(self) -> Dict[str, Any]:
        """
        Compute convergence statistics.
        
        Returns:
            Dictionary of convergence metrics
        """
        stats = {}
        
        for model in self.df["model"].unique():
            for dataset in self.df["dataset"].unique():
                subset = self.df[
                    (self.df["model"] == model) & 
                    (self.df["dataset"] == dataset)
                ]
                
                if len(subset) == 0:
                    continue
                
                # Find optimal depth (highest accuracy)
                optimal_row = subset.loc[subset["accuracy"].idxmax()]
                
                key = f"{model}_{dataset}"
                stats[key] = {
                    "optimal_depth": int(optimal_row["depth"]),
                    "max_accuracy": float(optimal_row["accuracy"]),
                    "avg_time_per_task": float(
                        optimal_row["elapsed_time_s"] / optimal_row["num_tasks"]
                    ) if optimal_row["num_tasks"] > 0 else 0
                }
        
        return stats
    
    def compare_models(self, dataset: str, depth: int) -> pd.DataFrame:
        """
        Compare models at fixed depth and dataset.
        
        Args:
            dataset: Dataset name
            depth: Recursion depth
            
        Returns:
            DataFrame comparing models
        """
        subset = self.df[
            (self.df["dataset"] == dataset) & 
            (self.df["depth"] == depth)
        ]
        
        return subset[["model", "accuracy", "elapsed_time_s"]].sort_values(
            "accuracy", ascending=False
        )
    
    def get_summary_table(self) -> pd.DataFrame:
        """
        Generate summary table across all experiments.
        
        Returns:
            DataFrame with summary statistics
        """
        summary = self.df.groupby(["model", "dataset"]).agg({
            "accuracy": ["mean", "max", "std"],
            "depth": "count",
            "elapsed_time_s": "mean"
        }).reset_index()
        
        summary.columns = [
            "model", "dataset",
            "avg_accuracy", "max_accuracy", "std_accuracy",
            "num_experiments", "avg_time_s"
        ]
        
        return summary.sort_values("max_accuracy", ascending=False)
    
    def export_to_csv(self, output_path: str):
        """Export results to CSV."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(output_path, index=False)
        logger.info(f"Exported results to {output_path}")
    
    def export_summary_to_markdown(self, output_path: str):
        """Export summary to Markdown table."""
        summary = self.get_summary_table()
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("# Benchmark Results Summary\n\n")
            f.write(summary.to_markdown(index=False))
            f.write("\n")
        
        logger.info(f"Exported summary to {output_path}")


def load_results_from_file(file_path: str) -> List[Dict[str, Any]]:
    """Load results from JSON file."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    return data.get("results", [])


def load_results_from_mongodb(
    uri: str,
    database: str,
    collection: str = "experiments"
) -> List[Dict[str, Any]]:
    """Load results from MongoDB."""
    try:
        from pymongo import MongoClient
        
        client = MongoClient(uri)
        db = client[database]
        coll = db[collection]
        
        results = list(coll.find({}, {"_id": 0}))
        
        client.close()
        
        logger.info(f"Loaded {len(results)} results from MongoDB")
        return results
        
    except ImportError:
        logger.error("pymongo not installed")
        return []
    except Exception as e:
        logger.error(f"Error loading from MongoDB: {e}")
        return []


# CLI for analysis
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze benchmark results")
    parser.add_argument(
        "--file",
        type=str,
        help="Path to results JSON file"
    )
    parser.add_argument(
        "--mongodb",
        type=str,
        help="MongoDB URI"
    )
    parser.add_argument(
        "--database",
        type=str,
        default="recursive_reasoning",
        help="MongoDB database name"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/analysis",
        help="Output directory"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load results
    if args.file:
        results = load_results_from_file(args.file)
    elif args.mongodb:
        results = load_results_from_mongodb(args.mongodb, args.database)
    else:
        parser.error("Specify --file or --mongodb")
    
    if not results:
        logger.error("No results found")
        exit(1)
    
    # Analyze
    analyzer = BenchmarkAnalyzer(results)
    
    # Export
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    analyzer.export_to_csv(str(output_dir / "results.csv"))
    analyzer.export_summary_to_markdown(str(output_dir / "summary.md"))
    
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60 + "\n")
    print(analyzer.get_summary_table())


