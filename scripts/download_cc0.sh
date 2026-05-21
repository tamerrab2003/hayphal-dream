#!/bin/bash
# Download CC0 videos from Pexels for training

set -e

OUTPUT_DIR="${1:-./videos}"
mkdir -p "$OUTPUT_DIR"

echo "Downloading CC0 videos from Pexels..."
echo "Note: This is a placeholder. Use Pexels API or manual download."
echo ""
echo "Recommended CC0 sources:"
echo "  - Pexels (pexels.com)"
echo "  - Pixabay (pixabay.com)"
echo "  - Coverr (coverr.co)"
echo "  - Mixkit (mixkit.co)"
echo ""
echo "Download videos to: $OUTPUT_DIR"
echo "Then run: hyphal-dream train $OUTPUT_DIR --output data/indexes"
