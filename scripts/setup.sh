#!/bin/bash
# Setup script for Hyphal-Dream

set -e

echo "🌿 Setting up Hyphal-Dream..."

# Check Python version
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Install package
echo "Installing Hyphal-Dream..."
pip install -e ".[all]"

# Create directories
mkdir -p data/models
mkdir -p data/indexes
mkdir -p output
mkdir -p videos

echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Download a model: hyphal-dream download --model wan_t2v_1.3b"
echo "  2. Generate video: hyphal-dream generate 'a cat playing piano' --output cat.mp4"
echo "  3. Train Memory Palace: hyphal-dream train ./videos --output data/indexes"
