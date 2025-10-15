"""
Recursive Reasoning Benchmark Package

Components:
- recursive_loop: Core recursive reasoning implementation
- adaptive_controller: ACT mechanism for dynamic stopping
- datasets: ARC-AGI and GSM8K loaders
- evaluator: Result evaluation and scoring
- model_wrapper: Local LLM inference (Ollama)
- benchmark: Orchestration and experiment running
- analysis: Metrics computation and analysis
- visualization: Plotting and visualization tools
"""

__version__ = "0.1.0"

from .recursive_loop import RecursiveReasoner, create_reasoner
from .adaptive_controller import AdaptiveRecursionController, MetaAgent
from .datasets import ARCAGIDataset, GSM8KDataset, DatasetFactory
from .evaluator import BenchmarkEvaluator, create_evaluator
from .model_wrapper import OllamaModel, ModelFactory
from .benchmark import BenchmarkRunner

__all__ = [
    "RecursiveReasoner",
    "create_reasoner",
    "AdaptiveRecursionController",
    "MetaAgent",
    "ARCAGIDataset",
    "GSM8KDataset",
    "DatasetFactory",
    "BenchmarkEvaluator",
    "create_evaluator",
    "OllamaModel",
    "ModelFactory",
    "BenchmarkRunner",
]


