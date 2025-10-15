"""
Benchmark Orchestration

Runs recursive reasoning benchmarks across multiple models and datasets.
Logs results to MongoDB and tracks metrics.
"""

import time
import argparse
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import logging
from tqdm import tqdm
import json

from .datasets import DatasetFactory, ARCTask, GSM8KProblem
from .model_wrapper import ModelFactory, OllamaModel
from .recursive_loop import RecursiveReasoner, create_reasoner, ReasoningTrace
from .evaluator import BenchmarkEvaluator, create_evaluator, EvaluationResult
from .adaptive_controller import MetaAgent, create_meta_agent

# MongoDB imports (optional)
try:
    from pymongo import MongoClient
    MONGODB_AVAILABLE = True
except ImportError:
    MONGODB_AVAILABLE = False
    logging.warning("MongoDB not available. Install pymongo for result persistence.")

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""
    model_names: List[str]
    dataset_name: str
    depths: List[int]
    max_samples: Optional[int] = None
    save_traces: bool = True
    use_adaptive_controller: bool = True


class BenchmarkRunner:
    """
    Main benchmark orchestration class.
    
    Coordinates:
    - Dataset loading
    - Model inference with recursive reasoning
    - Evaluation
    - Results logging
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize benchmark runner.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Initialize components
        self.evaluator = create_evaluator(config)
        self.meta_agent = create_meta_agent(config)
        
        # MongoDB connection
        self.mongodb_client = None
        self.mongodb_db = None
        if MONGODB_AVAILABLE:
            self._init_mongodb()
        
        # Results storage
        self.results = []
        
        logger.info("BenchmarkRunner initialized")
    
    def _init_mongodb(self):
        """Initialize MongoDB connection."""
        try:
            mongodb_config = self.config.get('mongodb', {})
            uri = mongodb_config.get('uri', 'mongodb://localhost:27017')
            database = mongodb_config.get('database', 'recursive_reasoning')
            
            self.mongodb_client = MongoClient(
                uri,
                serverSelectionTimeoutMS=mongodb_config.get('timeout_ms', 5000)
            )
            
            # Test connection
            self.mongodb_client.server_info()
            
            self.mongodb_db = self.mongodb_client[database]
            logger.info(f"✓ Connected to MongoDB: {database}")
            
        except Exception as e:
            logger.warning(f"MongoDB connection failed: {e}")
            self.mongodb_client = None
            self.mongodb_db = None
    
    def run_benchmark(
        self,
        model_name: str,
        dataset_name: str,
        depth: int,
        max_samples: Optional[int] = None,
        save_traces: bool = True,
        use_adaptive_controller: bool = True
    ) -> Dict[str, Any]:
        """
        Run benchmark for single model, dataset, and depth.
        
        Args:
            model_name: Name of model to evaluate
            dataset_name: Name of dataset
            depth: Recursion depth
            max_samples: Maximum samples to evaluate (None = all)
            save_traces: Whether to save full reasoning traces
            use_adaptive_controller: Whether to use adaptive controller
            
        Returns:
            Dictionary of results and metrics
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Benchmark: {model_name} | {dataset_name} | depth={depth}")
        logger.info(f"{'='*60}\n")
        
        # Load model
        model = ModelFactory.create(model_name, self.config)
        
        # Create reasoner
        reasoner = create_reasoner(
            model=model,
            config=self.config,
            use_adaptive_controller=use_adaptive_controller
        )
        
        # Load dataset
        dataset = DatasetFactory.create(dataset_name, self.config)
        
        # Load tasks/problems
        if dataset_name in ["arc_agi", "arc_agi_2"]:
            tasks = dataset.load_tasks("evaluation")
            if max_samples:
                tasks = tasks[:max_samples]
            return self._run_arc_benchmark(
                model, reasoner, tasks, depth, save_traces
            )
        elif dataset_name == "gsm8k":
            problems = dataset.load_problems("test")
            if max_samples:
                problems = problems[:max_samples]
            return self._run_gsm8k_benchmark(
                model, reasoner, problems, depth, save_traces
            )
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
    
    def _run_arc_benchmark(
        self,
        model: OllamaModel,
        reasoner: RecursiveReasoner,
        tasks: List[ARCTask],
        depth: int,
        save_traces: bool
    ) -> Dict[str, Any]:
        """Run benchmark on ARC-AGI tasks."""
        results = []
        traces = []
        
        start_time = time.time()
        
        for task in tqdm(tasks, desc=f"Evaluating (depth={depth})"):
            # Generate prompt
            prompt = task.to_text_prompt()
            
            # Run recursive reasoning
            trace = reasoner.recursive_reasoning(
                task=prompt,
                depth=depth,
                task_id=task.task_id,
                verbose=False
            )
            
            # Evaluate
            prediction = trace.final_answer
            result = self.evaluator.evaluate_arc_task(task, prediction)
            
            results.append(result)
            
            if save_traces:
                traces.append({
                    "task_id": task.task_id,
                    "trace": asdict(trace),
                    "result": result.to_dict()
                })
        
        elapsed_time = time.time() - start_time
        
        # Compute metrics
        metrics = self.evaluator.compute_metrics(results)
        
        # Aggregate results
        benchmark_result = {
            "model": model.name,
            "dataset": "arc_agi",
            "depth": depth,
            "num_tasks": len(tasks),
            "elapsed_time_s": elapsed_time,
            "metrics": metrics,
            "timestamp": time.time()
        }
        
        if save_traces:
            benchmark_result["traces"] = traces
        
        # Save to MongoDB
        if self.mongodb_db:
            self._save_to_mongodb(benchmark_result)
        
        # Log results
        logger.info(f"\nResults:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.2%}")
        logger.info(f"  Exact Match Rate: {metrics['exact_match_rate']:.2%}")
        logger.info(f"  Avg Grid Accuracy: {metrics['avg_grid_accuracy']:.2%}")
        logger.info(f"  Time: {elapsed_time:.1f}s")
        
        return benchmark_result
    
    def _run_gsm8k_benchmark(
        self,
        model: OllamaModel,
        reasoner: RecursiveReasoner,
        problems: List[GSM8KProblem],
        depth: int,
        save_traces: bool
    ) -> Dict[str, Any]:
        """Run benchmark on GSM8K problems."""
        results = []
        traces = []
        
        start_time = time.time()
        
        for i, problem in enumerate(tqdm(problems, desc=f"Evaluating (depth={depth})")):
            # Generate prompt
            prompt = problem.to_text_prompt()
            
            # Run recursive reasoning
            trace = reasoner.recursive_reasoning(
                task=prompt,
                depth=depth,
                task_id=f"gsm8k_{i}",
                verbose=False
            )
            
            # Evaluate
            prediction = trace.final_answer
            result = self.evaluator.evaluate_gsm8k_problem(problem, prediction)
            
            results.append(result)
            
            if save_traces:
                traces.append({
                    "task_id": f"gsm8k_{i}",
                    "trace": asdict(trace),
                    "result": result.to_dict()
                })
        
        elapsed_time = time.time() - start_time
        
        # Compute metrics
        metrics = self.evaluator.compute_metrics(results)
        
        # Aggregate results
        benchmark_result = {
            "model": model.name,
            "dataset": "gsm8k",
            "depth": depth,
            "num_tasks": len(problems),
            "elapsed_time_s": elapsed_time,
            "metrics": metrics,
            "timestamp": time.time()
        }
        
        if save_traces:
            benchmark_result["traces"] = traces
        
        # Save to MongoDB
        if self.mongodb_db:
            self._save_to_mongodb(benchmark_result)
        
        # Log results
        logger.info(f"\nResults:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.2%}")
        logger.info(f"  Time: {elapsed_time:.1f}s")
        
        return benchmark_result
    
    def _save_to_mongodb(self, result: Dict[str, Any]):
        """Save result to MongoDB."""
        try:
            collections = self.config.get('mongodb', {}).get('collections', {})
            experiments_collection = collections.get('experiments', 'experiments')
            
            collection = self.mongodb_db[experiments_collection]
            collection.insert_one(result)
            
            logger.debug(f"Saved result to MongoDB: {result['model']} @ depth={result['depth']}")
        except Exception as e:
            logger.error(f"Error saving to MongoDB: {e}")
    
    def run_full_benchmark(
        self,
        benchmark_config: BenchmarkConfig
    ) -> List[Dict[str, Any]]:
        """
        Run full benchmark across multiple configurations.
        
        Args:
            benchmark_config: BenchmarkConfig instance
            
        Returns:
            List of benchmark results
        """
        all_results = []
        
        for model_name in benchmark_config.model_names:
            for depth in benchmark_config.depths:
                result = self.run_benchmark(
                    model_name=model_name,
                    dataset_name=benchmark_config.dataset_name,
                    depth=depth,
                    max_samples=benchmark_config.max_samples,
                    save_traces=benchmark_config.save_traces,
                    use_adaptive_controller=benchmark_config.use_adaptive_controller
                )
                
                all_results.append(result)
        
        # Save summary
        self._save_summary(all_results)
        
        return all_results
    
    def _save_summary(self, results: List[Dict[str, Any]]):
        """Save summary of all results."""
        summary = {
            "total_experiments": len(results),
            "models": list(set(r['model'] for r in results)),
            "datasets": list(set(r['dataset'] for r in results)),
            "depths": list(set(r['depth'] for r in results)),
            "results": results,
            "timestamp": time.time()
        }
        
        # Save to file
        output_dir = Path("experiments/results")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / f"benchmark_{int(time.time())}.json"
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"\n✓ Results saved to: {output_file}")
    
    def close(self):
        """Close connections."""
        if self.mongodb_client:
            self.mongodb_client.close()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Run Recursive Reasoning Benchmark")
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model name (phi3, gemma2, mistral)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="arc_agi",
        help="Dataset name (arc_agi, gsm8k)"
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=3,
        help="Recursion depth"
    )
    parser.add_argument(
        "--depths",
        type=str,
        help="Comma-separated depths (e.g., '1,2,3,4,5')"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all models"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="Maximum samples to evaluate"
    )
    parser.add_argument(
        "--no-traces",
        action="store_true",
        help="Disable trace saving"
    )
    parser.add_argument(
        "--no-controller",
        action="store_true",
        help="Disable adaptive controller"
    )
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create runner
    runner = BenchmarkRunner(config)
    
    try:
        if args.all:
            # Run all models
            models = list(config.get('models', {}).keys())
            depths = [int(d) for d in args.depths.split(',')] if args.depths else [1, 2, 3, 4, 5]
            
            benchmark_config = BenchmarkConfig(
                model_names=models,
                dataset_name=args.dataset,
                depths=depths,
                max_samples=args.max_samples,
                save_traces=not args.no_traces,
                use_adaptive_controller=not args.no_controller
            )
            
            runner.run_full_benchmark(benchmark_config)
            
        else:
            # Run single configuration
            if not args.model:
                parser.error("--model required unless --all is specified")
            
            depths = [int(d) for d in args.depths.split(',')] if args.depths else [args.depth]
            
            for depth in depths:
                runner.run_benchmark(
                    model_name=args.model,
                    dataset_name=args.dataset,
                    depth=depth,
                    max_samples=args.max_samples,
                    save_traces=not args.no_traces,
                    use_adaptive_controller=not args.no_controller
                )
    
    finally:
        runner.close()


if __name__ == "__main__":
    main()


