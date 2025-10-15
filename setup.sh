#!/bin/bash

# Setup script for Recursive Reasoning Benchmark
echo "==================================================================="
echo "Recursive Reasoning Benchmark - Setup"
echo "==================================================================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data/{arc_agi,gsm8k,samples}
mkdir -p experiments/{results,logs}
mkdir -p notebooks

# Check if Ollama is installed
echo ""
if command -v ollama &> /dev/null; then
    echo "✓ Ollama is installed"
    echo "  Checking for models..."
    
    # List available models
    ollama list
    
    echo ""
    echo "To pull required models, run:"
    echo "  ollama pull phi3:mini"
    echo "  ollama pull gemma2:7b"
    echo "  ollama pull mistral:7b-instruct"
else
    echo "⚠ Ollama not found"
    echo "  Install from: https://ollama.ai"
fi

# Check MongoDB
echo ""
if pgrep -x mongod > /dev/null; then
    echo "✓ MongoDB is running"
else
    echo "⚠ MongoDB not running"
    echo "  Start with: sudo systemctl start mongod"
    echo "  Or use Docker: docker-compose up -d mongo"
fi

# Download datasets
echo ""
read -p "Download ARC-AGI and GSM8K datasets? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Downloading datasets..."
    python src/datasets.py --download
fi

echo ""
echo "==================================================================="
echo "Setup complete!"
echo "==================================================================="
echo ""
echo "Next steps:"
echo "1. Activate environment: source venv/bin/activate"
echo "2. Pull models: ollama pull phi3:mini"
echo "3. Start MongoDB: docker-compose up -d mongo"
echo "4. Run benchmark: python src/benchmark.py --model phi3 --dataset arc_agi --depth 3"
echo "5. Launch dashboard: streamlit run streamlit_app/app.py"
echo ""


