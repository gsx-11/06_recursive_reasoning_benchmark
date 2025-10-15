# Recursive Reasoning Benchmark

[![arXiv](https://img.shields.io/badge/arXiv-2510.04871-b31b1b.svg)](https://arxiv.org/abs/2510.04871)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A research-grade implementation reproducing and benchmarking **"Less is More: Recursive Reasoning with Tiny Networks"** (Jolicoeur-Martineau, 2025) with small local LLMs on ARC-AGI reasoning tasks.

## 🎯 Objective

Reproduce the Less is More recursive reasoning pipeline:
- Compare reasoning accuracy vs model size
- Analyze performance gains per recursion depth (1→5 iterations)
- Benchmark against ARC-AGI and other symbolic reasoning datasets

## 🧠 Core Hypothesis

> "Smaller models with recursive feedback loops can achieve high reasoning accuracy per FLOP, demonstrating efficiency and interpretability advantages."

## 🖥️ Hardware Requirements

**Tested Configuration:**
- CPU: Intel i5-14600KF
- RAM: 32 GB
- GPU: RTX 5060 Ti 16 GB
- OS: Linux (Ubuntu 22.04+, WSL2)

**Minimum Requirements:**
- GPU: 8GB+ VRAM (for quantized models)
- RAM: 16GB+
- Storage: 20GB+ free space

## 📚 Key Insights from the Paper

The **Tiny Recursive Model (TRM)** achieves:
- **45% accuracy on ARC-AGI-1** and **8% on ARC-AGI-2** with only **7M parameters**
- Uses a **single 2-layer network** (vs HRM's two 4-layer networks)
- **Nsup=16 deep supervision steps** for iterative improvement
- **87.4% on Sudoku-Extreme** (vs HRM's 55%)

**Core Components:**
1. **Recursive Latent Updates**: Model improves latent reasoning feature `z` through `n=6` iterations
2. **Deep Supervision**: Carries improved latent across Nsup=16 supervision steps
3. **No Fixed-Point Theorem**: Full backpropagation through recursion (vs 1-step approximation)
4. **Two Features**: Answer `y` and latent reasoning `z` (not hierarchical)

## 🚀 Quick Start

### Installation

```bash
# Clone repository
cd /home/npc11/work/portfolio/recursive_reasoning_benchmark

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download models (Ollama)
ollama pull phi3:mini
ollama pull gemma2:7b
ollama pull mistral:7b-instruct
```

### Download ARC-AGI Dataset

```bash
python src/datasets.py --download
```

### Run Benchmark

```bash
# Run single model with recursive reasoning
python src/benchmark.py --model phi3 --depth 3 --dataset arc_agi

# Run full benchmark suite
python src/benchmark.py --all --depths 1,2,3,4,5

# Launch Streamlit dashboard
streamlit run streamlit_app/app.py
```

## 🏗️ Repository Structure

```
recursive_reasoning_benchmark/
├── README.md
├── requirements.txt
├── config/
│   └── settings.yaml              # Configuration for models, datasets, MongoDB
├── data/
│   ├── arc_agi/                   # ARC-AGI dataset (auto-downloaded)
│   ├── gsm8k/                     # GSM8K math reasoning dataset
│   └── samples/                   # Sample tasks for quick testing
├── models/
│   ├── phi3/                      # Phi-3-Mini configs
│   ├── gemma/                     # Gemma-2-7B configs
│   └── mistral/                   # Mistral-7B-Instruct configs
├── src/
│   ├── recursive_loop.py          # Core recursive reasoning implementation
│   ├── evaluator.py               # Task evaluation and scoring
│   ├── datasets.py                # Dataset loaders (ARC-AGI, GSM8K)
│   ├── benchmark.py               # Benchmark orchestration
│   ├── analysis.py                # Metrics computation
│   └── visualization.py           # Plotting utilities
├── notebooks/
│   ├── reasoning_comparison.ipynb # Model comparison analysis
│   └── recursion_depth_study.ipynb # Depth vs accuracy study
├── streamlit_app/
│   └── app.py                     # Interactive dashboard
├── docker/
│   └── Dockerfile
├── docker-compose.yml
└── .env.example
```

## 🧩 Core Modules

### 1. `recursive_loop.py` - Recursive Self-Reflection Framework

Implements multi-step recursive reasoning with critique and refinement:

```python
def recursive_reasoning(model, task, depth=3):
    """Perform multi-step recursive reasoning."""
    answer = model.generate(task)
    history = [{"step": 0, "answer": answer}]
    
    for d in range(1, depth + 1):
        critique = model.generate(f"Critique this answer: {answer}")
        answer = model.generate(f"Refine using critique: {critique}")
        history.append({"step": d, "answer": answer})
    
    return history
```

### 2. `evaluator.py` - ARC-AGI Task Evaluation

Compares model outputs to expected patterns:

```python
def evaluate(task, prediction):
    """Compare model output to ARC-AGI expected pattern."""
    return {"correct": bool(prediction == task['solution']),
            "partial_match": compute_overlap(prediction, task['solution'])}
```

### 3. `benchmark.py` - Benchmark Orchestration

Runs all models across dataset splits:

```python
for model in models:
    for depth in [1, 2, 3, 4, 5]:
        results = run_recursive_benchmark(model, depth)
        log_to_mongo(results)
```

## 🧮 Datasets

### Primary: ARC-AGI

**Abstraction and Reasoning Corpus**
- Tasks: visual patterns, logic, abstraction
- ARC-AGI-1: 800 tasks
- ARC-AGI-2: 1120 tasks
- Format: JSON with input/output grids

### Secondary: GSM8K

**Grade School Math 8K**
- 8,500 math word problems
- Chain-of-thought reasoning

### Preprocessing

All datasets converted to text prompts:

```
Given examples of input/output grids:
Input: [[0,1,0], [1,0,1], [0,1,0]]
Output: [[1,0,1], [0,1,0], [1,0,1]]

Predict the correct output for:
Input: [[0,0,1], [0,1,0], [1,0,0]]
```

## 📊 Evaluation Metrics

| Metric | Definition |
|--------|------------|
| **Accuracy** | % tasks solved correctly |
| **Δ per recursion** | Accuracy(depth n) − Accuracy(depth n-1) |
| **Token efficiency** | Correct outputs / total tokens |
| **Compute efficiency** | Accuracy per GFLOP |
| **Convergence depth** | Steps until no improvement |

## ☁️ Data Storage & Logging

### MongoDB

Stores experiment metadata, results, and recursion traces.

```json
{
  "model": "Phi-3-Mini",
  "depth": 3,
  "dataset": "arc_agi",
  "accuracy": 0.47,
  "tokens": 820,
  "flops": 12.5e9,
  "timestamp": "2025-10-15T22:00:00Z",
  "trace": [...]
}
```

### Weights & Biases (Optional)

For experiment tracking and versioning.

```bash
export WANDB_API_KEY=your_key
python src/benchmark.py --wandb
```

## 📈 Streamlit Dashboard

Interactive visualization:

- **Model selector** dropdown
- **Recursion depth** slider (1-5)
- **Accuracy vs depth** line chart
- **Token efficiency** bar chart
- **MongoDB log viewer**

```bash
streamlit run streamlit_app/app.py
```

## 🧪 Research Extensions

### 1. Ablation Study
Evaluate recursive loop with/without critique step.

### 2. Tiny Network Distillation
Train a <1B distilled model using recursive traces from larger models.

### 3. Meta-Controller
Use a smaller "manager" model to dynamically control recursion depth.

### 4. Paper Replication
Compare ARC-AGI performance curves vs "Less is More" results.

## 🐳 Docker Setup

```bash
# Build and run
docker-compose up -d

# Access services
# - Streamlit: http://localhost:8501
# - MongoDB: localhost:27017
```

## 📋 Configuration

Edit `config/settings.yaml`:

```yaml
models:
  phi3:
    name: "phi3:mini"
    params: 3.8e9
    quantization: "q4_K_M"
  gemma2:
    name: "gemma2:7b"
    params: 7e9
    quantization: "q4_K_M"
  mistral:
    name: "mistral:7b-instruct"
    params: 7e9
    quantization: "q4_K_M"

reasoning:
  max_depth: 5
  critique_prompt: "Analyze your previous answer and identify potential errors."
  refinement_prompt: "Refine your answer based on the critique."

mongodb:
  uri: "mongodb://localhost:27017"
  database: "recursive_reasoning"
  collection: "experiments"
```

## 🔬 Reproducing Paper Results

To compare against TRM benchmarks:

```bash
# Sudoku-Extreme comparison
python src/benchmark.py --dataset sudoku --model tiny-trm --depth 3

# ARC-AGI comparison
python src/benchmark.py --dataset arc_agi --all-models --depths 1,2,3,4,5

# Generate comparison plots
python src/analysis.py --compare-paper
```

## 📖 Notebooks

- `reasoning_comparison.ipynb` - Compare Phi-3 vs Gemma vs Mistral
- `recursion_depth_study.ipynb` - Analyze accuracy gains per depth

## 🧰 Development

```bash
# Run tests
pytest tests/ -v

# Format code
black src/ streamlit_app/

# Lint
ruff check src/

# Type checking
mypy src/
```

## 📝 Citation

```bibtex
@article{jolicoeur2025less,
  title={Less is More: Recursive Reasoning with Tiny Networks},
  author={Jolicoeur-Martineau, Alexia},
  journal={arXiv preprint arXiv:2510.04871},
  year={2025}
}
```

## 🤝 Contributing

Contributions welcome! Please open an issue or PR.

## 📄 License

MIT License - see LICENSE file.

## 🙏 Acknowledgments

- **Paper**: Alexia Jolicoeur-Martineau (Samsung SAIL Montreal)
- **ARC-AGI**: François Chollet
- **Models**: Microsoft (Phi-3), Google (Gemma), Mistral AI

---

**Status**: 🚀 Active Development

For questions: open an issue or discussion.


