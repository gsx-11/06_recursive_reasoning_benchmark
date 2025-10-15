# Quick Start Guide

Get started with the Recursive Reasoning Benchmark in 5 minutes!

## Prerequisites

- Python 3.10+
- Docker (optional, for MongoDB and containers)
- [Ollama](https://ollama.ai) installed
- 16GB+ RAM
- GPU recommended (but not required)

## Installation

### 1. Automated Setup

```bash
# Run the setup script
chmod +x setup.sh
./setup.sh
```

### 2. Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download datasets
python src/datasets.py --download
```

## Pull Models

```bash
# Phi-3 Mini (3.8B parameters, quantized)
ollama pull phi3:mini

# Gemma 2 (7B parameters, quantized)
ollama pull gemma2:7b

# Mistral (7B parameters, quantized)
ollama pull mistral:7b-instruct
```

## Start MongoDB

### Option 1: Docker (Recommended)

```bash
docker-compose up -d mongo
```

### Option 2: Local MongoDB

```bash
# Ubuntu/Debian
sudo systemctl start mongod

# macOS
brew services start mongodb-community
```

## Run Your First Benchmark

### Single Experiment

```bash
# Run Phi-3 on ARC-AGI with depth=3
python src/benchmark.py \
    --model phi3 \
    --dataset arc_agi \
    --depth 3 \
    --max-samples 10
```

### Full Benchmark Suite

```bash
# Run all models across multiple depths
python src/benchmark.py \
    --all \
    --depths 1,2,3,4,5 \
    --dataset arc_agi \
    --max-samples 50
```

### With Adaptive Controller

```bash
# Let the meta-agent decide when to stop
python src/benchmark.py \
    --model phi3 \
    --dataset arc_agi \
    --depth 5 \
    --max-samples 20
# (Adaptive controller is enabled by default)
```

### Without Adaptive Controller

```bash
# Fixed depth, no early stopping
python src/benchmark.py \
    --model phi3 \
    --dataset arc_agi \
    --depth 3 \
    --no-controller
```

## Launch Dashboard

```bash
# Start Streamlit dashboard
streamlit run streamlit_app/app.py
```

Then open http://localhost:8501 in your browser.

## Docker Deployment

### Full Stack

```bash
# Start all services (MongoDB + Streamlit)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Dashboard Only

```bash
docker-compose up -d mongo streamlit
```

Access dashboard at http://localhost:8501

## Example Workflows

### Workflow 1: Quick Test

```bash
# Test with small sample
python src/benchmark.py \
    --model phi3 \
    --dataset arc_agi \
    --depth 2 \
    --max-samples 5

# View results
streamlit run streamlit_app/app.py
```

### Workflow 2: Depth Study

```bash
# Study recursion depth effects
python src/benchmark.py \
    --model phi3 \
    --dataset arc_agi \
    --depths 1,2,3,4,5 \
    --max-samples 100

# Analyze results
python src/analysis.py \
    --mongodb mongodb://localhost:27017 \
    --output experiments/analysis
```

### Workflow 3: Model Comparison

```bash
# Compare all models at depth=3
python src/benchmark.py \
    --all \
    --depth 3 \
    --dataset arc_agi \
    --max-samples 50

# View comparison in dashboard
streamlit run streamlit_app/app.py
```

## Troubleshooting

### Ollama Connection Error

```bash
# Check if Ollama is running
ollama list

# Start Ollama (if needed)
ollama serve
```

### MongoDB Connection Error

```bash
# Check MongoDB status
docker ps | grep mongo

# Or for local MongoDB
sudo systemctl status mongod

# Restart MongoDB
docker-compose restart mongo
```

### CUDA Out of Memory

```bash
# Use smaller batch size or fewer samples
python src/benchmark.py \
    --model phi3 \
    --dataset arc_agi \
    --depth 2 \
    --max-samples 10
```

### Model Not Found

```bash
# List available models
ollama list

# Pull required model
ollama pull phi3:mini
```

## What's Next?

1. **Explore Results**: Open the dashboard and analyze accuracy vs depth curves
2. **Read the Paper**: Check out the original "Less is More" paper for insights
3. **Extend the Benchmark**: Add your own datasets or models
4. **Tune Parameters**: Experiment with different recursion depths and controller settings
5. **Publish Results**: Export data and create publication-ready plots

## Configuration

Edit `config/settings.yaml` to customize:

- Model parameters
- Recursion settings
- Adaptive controller thresholds
- MongoDB connection
- Dataset paths

## Getting Help

- **Issues**: Open an issue on GitHub
- **Documentation**: See `README.md` for detailed docs
- **Examples**: Check `notebooks/` for Jupyter examples

## Resources

- [Paper](https://arxiv.org/abs/2510.04871): "Less is More: Recursive Reasoning with Tiny Networks"
- [ARC-AGI](https://arcprize.org/): Official ARC-AGI challenge
- [Ollama](https://ollama.ai): Local LLM inference
- [Streamlit](https://streamlit.io): Dashboard framework

---

Happy benchmarking! 🚀


