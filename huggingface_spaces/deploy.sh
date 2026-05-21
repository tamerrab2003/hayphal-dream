#!/bin/bash
# Deploy Hyphal-Dream to HuggingFace Spaces using huggingface-cli upload
# This avoids git authentication issues entirely

set -e

SPACE_NAME="${1:-tamerrab2003/hyphal-dream}"

echo "🌿 Deploying Hyphal-Dream to HuggingFace Spaces"
echo "Space: $SPACE_NAME"

# Check if we're in the huggingface_spaces directory
if [ ! -f "app.py" ]; then
    echo "[ERROR] Run this script from the huggingface_spaces/ directory"
    echo "  cd huggingface_spaces"
    echo "  ./deploy.sh"
    exit 1
fi

# Check if huggingface-cli is installed
if ! command -v huggingface-cli &> /dev/null; then
    echo "[INFO] Installing huggingface_hub CLI..."
    pip install -U "huggingface_hub[cli]"
fi

# Check if logged in
if ! huggingface-cli whoami &> /dev/null; then
    echo "[INFO] Not logged in. Please run: huggingface-cli login"
    echo "  Get token from: https://huggingface.co/settings/tokens"
    echo "  Token needs 'write' permission"
    exit 1
fi

echo "[INFO] Uploading files to HuggingFace Spaces..."
echo "[INFO] This will replace all files in the Space."

# Upload current directory to Space
# --delete="*" removes old files, then uploads new ones
huggingface-cli upload $SPACE_NAME . .     --repo-type=space     --delete="*"     --commit-message="Deploy Hyphal-Dream v4.0"     --commit-description="Bio-inspired video generation with retrieval + sparse diffusion"

echo ""
echo "✅ Deployed successfully!"
echo "URL: https://huggingface.co/spaces/$SPACE_NAME"
echo ""
echo "Note: First build takes ~10-15 minutes (downloads model weights)"
echo "Check logs at: https://huggingface.co/spaces/$SPACE_NAME/logs"
