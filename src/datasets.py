"""
Dataset Loaders for Recursive Reasoning Benchmark

Supports:
- ARC-AGI (Abstraction and Reasoning Corpus)
- ARC-AGI-2
- GSM8K (Grade School Math)
- ConceptARC
"""

import json
import os
import requests
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class ARCTask:
    """Single ARC-AGI task."""
    task_id: str
    train: List[Dict[str, List[List[int]]]] = field(default_factory=list)
    test: List[Dict[str, List[List[int]]]] = field(default_factory=list)
    
    def to_text_prompt(self, include_test_input: bool = True) -> str:
        """
        Convert ARC task to text prompt for LLM.
        
        Args:
            include_test_input: Whether to include test input
            
        Returns:
            Text prompt describing the task
        """
        prompt = "You are solving an abstract reasoning task.\n\n"
        prompt += "Given the following input-output examples:\n\n"
        
        # Add training examples
        for i, example in enumerate(self.train, 1):
            prompt += f"Example {i}:\n"
            prompt += f"Input grid:\n{self._format_grid(example['input'])}\n"
            prompt += f"Output grid:\n{self._format_grid(example['output'])}\n\n"
        
        # Add test input
        if include_test_input and self.test:
            prompt += "Now, predict the output for this test input:\n"
            prompt += f"Input grid:\n{self._format_grid(self.test[0]['input'])}\n\n"
            prompt += "Provide the output grid following the pattern from the examples.\n"
            prompt += "Format your answer as a grid using the same notation."
        
        return prompt
    
    def _format_grid(self, grid: List[List[int]]) -> str:
        """Format grid as text."""
        return "\n".join([" ".join(map(str, row)) for row in grid])
    
    def get_expected_output(self, test_index: int = 0) -> List[List[int]]:
        """Get expected output for test case."""
        if test_index < len(self.test):
            return self.test[test_index]['output']
        return []


@dataclass
class GSM8KProblem:
    """Single GSM8K math problem."""
    question: str
    answer: str
    solution_steps: Optional[List[str]] = None
    
    def to_text_prompt(self) -> str:
        """Convert to text prompt."""
        return f"Solve this math problem step by step:\n\n{self.question}\n\nProvide your answer:"


class ARCAGIDataset:
    """
    ARC-AGI Dataset Loader.
    
    Downloads and loads ARC-AGI tasks from JSON files.
    """
    
    def __init__(self, data_path: str, download_if_missing: bool = True):
        """
        Initialize ARC-AGI dataset.
        
        Args:
            data_path: Path to ARC data directory
            download_if_missing: Whether to download if data not found
        """
        self.data_path = Path(data_path)
        self.download_if_missing = download_if_missing
        
        if not self.data_path.exists() and download_if_missing:
            self.download()
    
    def download(self):
        """Download ARC-AGI dataset from GitHub."""
        logger.info("Downloading ARC-AGI dataset...")
        
        url = "https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.zip"
        zip_path = self.data_path.parent / "arc_agi.zip"
        
        # Create directory
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Download
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        logger.info(f"Downloaded to {zip_path}")
        
        # Extract
        logger.info("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.data_path.parent)
        
        # Rename extracted folder
        extracted = self.data_path.parent / "ARC-AGI-master" / "data"
        if extracted.exists():
            extracted.rename(self.data_path)
        
        # Cleanup
        zip_path.unlink()
        logger.info(f"ARC-AGI dataset ready at {self.data_path}")
    
    def load_tasks(self, split: str = "training") -> List[ARCTask]:
        """
        Load tasks from split.
        
        Args:
            split: One of 'training', 'evaluation', 'test'
            
        Returns:
            List of ARCTask objects
        """
        split_path = self.data_path / split
        
        if not split_path.exists():
            logger.warning(f"Split path not found: {split_path}")
            return []
        
        tasks = []
        
        for json_file in split_path.glob("*.json"):
            task_id = json_file.stem
            
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            task = ARCTask(
                task_id=task_id,
                train=data.get('train', []),
                test=data.get('test', [])
            )
            tasks.append(task)
        
        logger.info(f"Loaded {len(tasks)} tasks from {split}")
        return tasks
    
    def get_task(self, task_id: str, split: str = "training") -> Optional[ARCTask]:
        """Get specific task by ID."""
        split_path = self.data_path / split / f"{task_id}.json"
        
        if not split_path.exists():
            logger.warning(f"Task not found: {task_id}")
            return None
        
        with open(split_path, 'r') as f:
            data = json.load(f)
        
        return ARCTask(
            task_id=task_id,
            train=data.get('train', []),
            test=data.get('test', [])
        )


class GSM8KDataset:
    """
    GSM8K Dataset Loader.
    
    Grade School Math 8K problems.
    """
    
    def __init__(self, data_path: str, download_if_missing: bool = True):
        """Initialize GSM8K dataset."""
        self.data_path = Path(data_path)
        self.download_if_missing = download_if_missing
        
        if not self.data_path.exists() and download_if_missing:
            self.download()
    
    def download(self):
        """Download GSM8K dataset."""
        logger.info("Downloading GSM8K dataset...")
        
        base_url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data"
        
        self.data_path.mkdir(parents=True, exist_ok=True)
        
        for split in ["train.jsonl", "test.jsonl"]:
            url = f"{base_url}/{split}"
            dest = self.data_path / split
            
            response = requests.get(url)
            response.raise_for_status()
            
            with open(dest, 'w') as f:
                f.write(response.text)
            
            logger.info(f"Downloaded {split}")
        
        logger.info(f"GSM8K dataset ready at {self.data_path}")
    
    def load_problems(self, split: str = "train") -> List[GSM8KProblem]:
        """
        Load problems from split.
        
        Args:
            split: One of 'train', 'test'
            
        Returns:
            List of GSM8KProblem objects
        """
        file_path = self.data_path / f"{split}.jsonl"
        
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            return []
        
        problems = []
        
        with open(file_path, 'r') as f:
            for line in f:
                data = json.load(line.strip())
                
                problem = GSM8KProblem(
                    question=data.get('question', ''),
                    answer=data.get('answer', '')
                )
                problems.append(problem)
        
        logger.info(f"Loaded {len(problems)} problems from {split}")
        return problems


class DatasetFactory:
    """Factory for creating dataset loaders."""
    
    @staticmethod
    def create(
        dataset_name: str,
        config: Dict[str, Any]
    ):
        """
        Create dataset loader from config.
        
        Args:
            dataset_name: Name of dataset
            config: Configuration dictionary
            
        Returns:
            Dataset loader instance
        """
        datasets_config = config.get('datasets', {})
        
        if dataset_name == "arc_agi":
            dataset_config = datasets_config.get('arc_agi', {})
            train_path = dataset_config.get('train_path', 'data/arc_agi/training')
            return ARCAGIDataset(data_path=str(Path(train_path).parent))
        
        elif dataset_name == "arc_agi_2":
            dataset_config = datasets_config.get('arc_agi_2', {})
            eval_path = dataset_config.get('eval_path', 'data/arc_agi/arc_agi_2_evaluation')
            return ARCAGIDataset(data_path=str(Path(eval_path).parent))
        
        elif dataset_name == "gsm8k":
            dataset_config = datasets_config.get('gsm8k', {})
            train_path = dataset_config.get('train_path', 'data/gsm8k/train.jsonl')
            return GSM8KDataset(data_path=str(Path(train_path).parent))
        
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")


def download_all_datasets(config: Dict[str, Any]):
    """
    Download all configured datasets.
    
    Args:
        config: Configuration dictionary
    """
    logger.info("Downloading all datasets...")
    
    datasets = ["arc_agi", "gsm8k"]
    
    for dataset_name in datasets:
        try:
            dataset = DatasetFactory.create(dataset_name, config)
            logger.info(f"✓ {dataset_name} ready")
        except Exception as e:
            logger.error(f"✗ Failed to download {dataset_name}: {e}")
    
    logger.info("Dataset download complete!")


# CLI for downloading datasets
if __name__ == "__main__":
    import argparse
    import yaml
    
    parser = argparse.ArgumentParser(description="Download ARC-AGI and other datasets")
    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download all datasets"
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
    
    if args.download:
        download_all_datasets(config)
    else:
        # Test load
        arc_dataset = ARCAGIDataset("data/arc_agi")
        tasks = arc_dataset.load_tasks("training")
        print(f"Loaded {len(tasks)} ARC-AGI training tasks")
        
        if tasks:
            print("\nExample task prompt:")
            print(tasks[0].to_text_prompt())


