# Quick Start Guide

## Step 1: Install

```bash
git clone https://github.com/hyphal-dream/hyphal-dream.git
cd hyphal-dream
pip install -e ".[all]"
```

## Step 2: Download Model

### Option A: Using the download script (recommended)

```bash
# Download Wan 2.1 1.3B (~5.5 GB)
python scripts/download_models.py --model wan_t2v_1.3b --method huggingface --output ./models

# Or use ModelScope for faster download (China)
python scripts/download_models.py --model wan_t2v_1.3b --method modelscope --output ./models
```

### Option B: Using huggingface-cli directly

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir ./models/wan_t2v_1.3b
```

### Option C: Using diffusers (auto-download)

```python
from hyphal_dream import HyphalDream

# This will automatically download on first use
dream = HyphalDream(model_name="wan_t2v_1.3b")
```

## Step 3: Generate Your First Video

```python
from hyphal_dream import HyphalDream

# Initialize
dream = HyphalDream(
    model_name="wan_t2v_1.3b",
    quantization="int8",  # Optional: reduces VRAM
    device="cuda",
)

# Generate
frames = dream.generate(
    prompt="a beautiful sunset over the ocean, cinematic lighting",
    num_frames=81,
    height=480,
    width=480,
    output_path="sunset.mp4",
)
```

## Step 4: Train Memory Palace (Optional)

### Download CC0 videos

```bash
# Get free API key at https://www.pexels.com/api/
python scripts/download_cc0_videos.py     --api-key YOUR_PEXELS_API_KEY     --queries nature city people animals     --output ./videos     --per-query 20
```

### Process videos into Memory Palace

```bash
hyphal-dream train ./videos --output data/indexes
```

### Generate with Memory Palace

```python
dream = HyphalDream(
    model_name="wan_t2v_1.3b",
    memory_palace_path="data/indexes/memory_palace.pkl",
)

frames = dream.generate("a cat playing piano")
```

## Step 5: Run Benchmarks

```bash
hyphal-dream benchmark --model wan_t2v_1.3b --output benchmark.json
```

## Step 6: Start API Server

```bash
hyphal-dream serve --host 0.0.0.0 --port 8000
```

Then use the API:
```bash
curl -X POST http://localhost:8000/generate   -H "Content-Type: application/json"   -d '{"prompt": "a cat playing piano", "num_frames": 81}'
```

## Troubleshooting

### Out of VRAM
```python
# Use quantization
dream = HyphalDream(model_name="wan_t2v_1.3b", quantization="int8")

# Or use CPU (slower)
dream = HyphalDream(model_name="wan_t2v_1.3b", device="cpu")
```

### Model download fails
- Check internet connection
- Try ModelScope mirror for China
- Use `huggingface-cli login` if model requires auth

### CUDA not available
- Install CUDA-enabled PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
- Or use CPU mode (much slower)

## Next Steps

- Read `docs/architecture.md` for system design
- Read `docs/api_reference.md` for full API
- Check `examples/` for more usage patterns
- File patent using `paper/` documentation
