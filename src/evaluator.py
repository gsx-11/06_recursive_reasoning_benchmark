"""
Evaluator for Recursive Reasoning Benchmark

Handles scoring and evaluation of model outputs against ground truth.
Supports:
- ARC-AGI grid comparison
- GSM8K answer extraction and matching
- Partial credit scoring
"""

import re
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import logging

from .datasets import ARCTask, GSM8KProblem

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of evaluating a single prediction."""
    task_id: str
    correct: bool
    partial_score: float = 0.0
    exact_match: bool = False
    grid_accuracy: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "task_id": self.task_id,
            "correct": self.correct,
            "partial_score": self.partial_score,
            "exact_match": self.exact_match,
            "grid_accuracy": self.grid_accuracy,
            **self.metadata
        }


class ARCEvaluator:
    """
    Evaluator for ARC-AGI tasks.
    
    Compares predicted grids against expected outputs.
    """
    
    def __init__(self, strict: bool = True):
        """
        Initialize ARC evaluator.
        
        Args:
            strict: Whether to require exact match (vs partial credit)
        """
        self.strict = strict
    
    def evaluate(
        self,
        task: ARCTask,
        prediction: str,
        test_index: int = 0
    ) -> EvaluationResult:
        """
        Evaluate prediction against task.
        
        Args:
            task: ARCTask instance
            prediction: Model's predicted output (as text)
            test_index: Which test case to evaluate
            
        Returns:
            EvaluationResult
        """
        expected_output = task.get_expected_output(test_index)
        
        if not expected_output:
            logger.warning(f"No expected output for task {task.task_id}")
            return EvaluationResult(
                task_id=task.task_id,
                correct=False,
                metadata={"error": "no_expected_output"}
            )
        
        # Parse predicted grid from text
        predicted_grid = self._parse_grid_from_text(prediction)
        
        if predicted_grid is None:
            logger.warning(f"Could not parse grid from prediction for task {task.task_id}")
            return EvaluationResult(
                task_id=task.task_id,
                correct=False,
                metadata={"error": "parse_failure", "prediction": prediction[:200]}
            )
        
        # Compare grids
        exact_match = self._grids_equal(predicted_grid, expected_output)
        grid_accuracy = self._grid_accuracy(predicted_grid, expected_output)
        
        # Determine correctness
        if self.strict:
            correct = exact_match
        else:
            correct = grid_accuracy > 0.8  # 80% threshold for partial credit
        
        return EvaluationResult(
            task_id=task.task_id,
            correct=correct,
            partial_score=grid_accuracy,
            exact_match=exact_match,
            grid_accuracy=grid_accuracy,
            metadata={
                "predicted_shape": np.array(predicted_grid).shape if predicted_grid else None,
                "expected_shape": np.array(expected_output).shape
            }
        )
    
    def _parse_grid_from_text(self, text: str) -> Optional[List[List[int]]]:
        """
        Parse grid from model output text.
        
        Handles various formats:
        - "0 1 2\n3 4 5"
        - "[[0,1,2],[3,4,5]]"
        - "Output grid:\n0 1 2\n3 4 5"
        """
        # Try JSON format first
        json_match = re.search(r'\[\[.*?\]\]', text, re.DOTALL)
        if json_match:
            try:
                import json
                grid = json.loads(json_match.group())
                return grid
            except:
                pass
        
        # Try plain grid format
        lines = text.strip().split('\n')
        grid = []
        
        for line in lines:
            # Skip empty lines and headers
            line = line.strip()
            if not line or any(keyword in line.lower() for keyword in ['output', 'grid', 'answer', ':']):
                continue
            
            # Parse numbers
            numbers = re.findall(r'\d+', line)
            if numbers:
                row = [int(n) for n in numbers]
                grid.append(row)
        
        if grid and len(grid) > 0:
            return grid
        
        return None
    
    def _grids_equal(self, grid1: List[List[int]], grid2: List[List[int]]) -> bool:
        """Check if two grids are exactly equal."""
        try:
            return np.array_equal(np.array(grid1), np.array(grid2))
        except:
            return False
    
    def _grid_accuracy(self, predicted: List[List[int]], expected: List[List[int]]) -> float:
        """
        Compute cell-wise accuracy between grids.
        
        Returns:
            Accuracy as float 0-1
        """
        try:
            pred_arr = np.array(predicted)
            exp_arr = np.array(expected)
            
            # Check shapes
            if pred_arr.shape != exp_arr.shape:
                # Penalize shape mismatch
                return 0.0
            
            # Compute accuracy
            matches = (pred_arr == exp_arr).sum()
            total = pred_arr.size
            
            return matches / total if total > 0 else 0.0
            
        except Exception as e:
            logger.error(f"Error computing grid accuracy: {e}")
            return 0.0


class GSM8KEvaluator:
    """
    Evaluator for GSM8K math problems.
    
    Extracts numerical answers and compares.
    """
    
    def __init__(self, tolerance: float = 1e-4):
        """
        Initialize GSM8K evaluator.
        
        Args:
            tolerance: Numerical tolerance for answer matching
        """
        self.tolerance = tolerance
    
    def evaluate(
        self,
        problem: GSM8KProblem,
        prediction: str
    ) -> EvaluationResult:
        """
        Evaluate prediction against problem.
        
        Args:
            problem: GSM8KProblem instance
            prediction: Model's predicted solution
            
        Returns:
            EvaluationResult
        """
        expected_answer = self._extract_answer(problem.answer)
        predicted_answer = self._extract_answer(prediction)
        
        if expected_answer is None:
            return EvaluationResult(
                task_id=problem.question[:50],
                correct=False,
                metadata={"error": "no_expected_answer"}
            )
        
        if predicted_answer is None:
            return EvaluationResult(
                task_id=problem.question[:50],
                correct=False,
                metadata={"error": "no_predicted_answer", "prediction": prediction[:200]}
            )
        
        # Compare answers
        correct = abs(predicted_answer - expected_answer) <= self.tolerance
        
        return EvaluationResult(
            task_id=problem.question[:50],
            correct=correct,
            exact_match=correct,
            partial_score=1.0 if correct else 0.0,
            metadata={
                "expected_answer": expected_answer,
                "predicted_answer": predicted_answer
            }
        )
    
    def _extract_answer(self, text: str) -> Optional[float]:
        """
        Extract numerical answer from text.
        
        Looks for patterns like:
        - "#### 42"
        - "The answer is 42"
        - "= 42"
        """
        # GSM8K format: #### answer
        gsm8k_match = re.search(r'####\s*([-+]?\d*\.?\d+)', text)
        if gsm8k_match:
            return float(gsm8k_match.group(1))
        
        # "answer is X" pattern
        answer_match = re.search(r'answer is\s*([-+]?\d*\.?\d+)', text, re.IGNORECASE)
        if answer_match:
            return float(answer_match.group(1))
        
        # Last number in text
        numbers = re.findall(r'[-+]?\d*\.?\d+', text)
        if numbers:
            return float(numbers[-1])
        
        return None


class BenchmarkEvaluator:
    """
    Main evaluator that handles multiple dataset types.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize benchmark evaluator."""
        self.config = config
        self.arc_evaluator = ARCEvaluator(strict=True)
        self.gsm8k_evaluator = GSM8KEvaluator()
    
    def evaluate_arc_task(
        self,
        task: ARCTask,
        prediction: str,
        test_index: int = 0
    ) -> EvaluationResult:
        """Evaluate ARC-AGI task."""
        return self.arc_evaluator.evaluate(task, prediction, test_index)
    
    def evaluate_gsm8k_problem(
        self,
        problem: GSM8KProblem,
        prediction: str
    ) -> EvaluationResult:
        """Evaluate GSM8K problem."""
        return self.gsm8k_evaluator.evaluate(problem, prediction)
    
    def evaluate_batch(
        self,
        predictions: List[Tuple[Any, str]],
        dataset_type: str
    ) -> List[EvaluationResult]:
        """
        Evaluate batch of predictions.
        
        Args:
            predictions: List of (task/problem, prediction) tuples
            dataset_type: Type of dataset ('arc_agi' or 'gsm8k')
            
        Returns:
            List of EvaluationResult
        """
        results = []
        
        for task_or_problem, prediction in predictions:
            if dataset_type == "arc_agi":
                result = self.evaluate_arc_task(task_or_problem, prediction)
            elif dataset_type == "gsm8k":
                result = self.evaluate_gsm8k_problem(task_or_problem, prediction)
            else:
                logger.warning(f"Unknown dataset type: {dataset_type}")
                continue
            
            results.append(result)
        
        return results
    
    def compute_metrics(
        self,
        results: List[EvaluationResult]
    ) -> Dict[str, float]:
        """
        Compute aggregate metrics from results.
        
        Args:
            results: List of EvaluationResult
            
        Returns:
            Dictionary of metrics
        """
        if not results:
            return {}
        
        total = len(results)
        correct = sum(1 for r in results if r.correct)
        exact_matches = sum(1 for r in results if r.exact_match)
        
        avg_partial_score = np.mean([r.partial_score for r in results])
        avg_grid_accuracy = np.mean([r.grid_accuracy for r in results if r.grid_accuracy > 0])
        
        return {
            "accuracy": correct / total,
            "exact_match_rate": exact_matches / total,
            "avg_partial_score": avg_partial_score,
            "avg_grid_accuracy": avg_grid_accuracy if not np.isnan(avg_grid_accuracy) else 0.0,
            "total_tasks": total,
            "correct_tasks": correct
        }


def create_evaluator(config: Dict[str, Any]) -> BenchmarkEvaluator:
    """
    Factory function to create evaluator from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        BenchmarkEvaluator instance
    """
    return BenchmarkEvaluator(config)


