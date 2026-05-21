#!/usr/bin/env python3
"""
Model download script for Hyphal-Dream.
Verified against HuggingFace diffusers docs (2026).

Supports:
- huggingface-cli download (recommended)
- modelscope-cli download (China mirror, faster)
- diffusers from_pretrained() with cache_dir

Usage:
    python download_models.py --model wan_t2v_1.3b --method huggingface
    python download_models.py --model cogvideox_5b --method modelscope
    python download_models.py --model all --method huggingface
"""
import argparse
import sys
import os
from pathlib import Path
import subprocess


MODEL_REPOS = {
    "wan_t2v_1.3b": {
        "huggingface": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "modelscope": "Wan-AI/Wan2.1-T2V-1.3B",
        "size_gb": 5.5,
        "files": ["config.json", "diffusion_pytorch_model.safetensors", 
                  "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                  "scheduler/scheduler_config.json", "tokenizer/"],
    },
    "wan_t2v_14b": {
        "huggingface": "Wan-AI/Wan2.1-T2V-14B",
        "modelscope": "Wan-AI/Wan2.1-T2V-14B",
        "size_gb": 28.0,
        "files": ["config.json", "diffusion_pytorch_model.safetensors"],
    },
    "cogvideox_5b": {
        "huggingface": "THUDM/CogVideoX-5b",
        "modelscope": "THUDM/CogVideoX-5b",
        "size_gb": 19.0,
        "files": ["config.json", "diffusion_pytorch_model.safetensors"],
    },
    "hunyuanvideo": {
        "huggingface": "tencent/HunyuanVideo",
        "modelscope": "tencent/HunyuanVideo",
        "size_gb": 24.0,
        "files": ["config.json", "diffusion_pytorch_model.safetensors"],
    },
    "mochi_1": {
        "huggingface": "genmo/mochi-1-preview",
        "modelscope": None,
        "size_gb": 42.0,
        "files": ["config.json", "diffusion_pytorch_model.safetensors"],
    },
}


def download_huggingface(model_name: str, local_dir: str, token: str = None):
    """Download using huggingface-cli."""
    repo = MODEL_REPOS[model_name]["huggingface"]

    cmd = [
        "huggingface-cli", "download",
        repo,
        "--local-dir", local_dir,
        "--local-dir-use-symlinks", "False",
    ]

    if token:
        cmd.extend(["--token", token])

    print(f"[DOWNLOAD] HuggingFace: {repo} -> {local_dir}")
    print(f"[DOWNLOAD] Expected size: ~{MODEL_REPOS[model_name]['size_gb']} GB")
    print(f"[DOWNLOAD] Command: {' '.join(cmd)}")
    print("")

    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode != 0:
        print(f"[ERROR] Download failed with code {result.returncode}")
        return False

    return True


def download_modelscope(model_name: str, local_dir: str):
    """Download using modelscope-cli (China mirror, faster)."""
    repo = MODEL_REPOS[model_name]["modelscope"]

    if repo is None:
        print(f"[ERROR] ModelScope not available for {model_name}")
        return False

    cmd = [
        "modelscope", "download",
        "--model", repo,
        "--local_dir", local_dir,
    ]

    print(f"[DOWNLOAD] ModelScope: {repo} -> {local_dir}")
    print(f"[DOWNLOAD] Expected size: ~{MODEL_REPOS[model_name]['size_gb']} GB")
    print(f"[DOWNLOAD] Command: {' '.join(cmd)}")
    print("")

    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode != 0:
        print(f"[ERROR] Download failed with code {result.returncode}")
        return False

    return True


def download_diffusers(model_name: str, cache_dir: str):
    """Download using diffusers from_pretrained (automatic caching)."""
    try:
        from diffusers import WanPipeline, CogVideoXPipeline, HunyuanVideoPipeline
        from transformers import CLIPTextModel, CLIPTokenizer

        repo = MODEL_REPOS[model_name]["huggingface"]

        print(f"[DOWNLOAD] Diffusers: {repo} -> {cache_dir}")
        print(f"[DOWNLOAD] This will download and cache automatically.")
        print("")

        if "wan" in model_name:
            pipe = WanPipeline.from_pretrained(repo, cache_dir=cache_dir)
        elif "cogvideo" in model_name:
            pipe = CogVideoXPipeline.from_pretrained(repo, cache_dir=cache_dir)
        elif "hunyuan" in model_name:
            pipe = HunyuanVideoPipeline.from_pretrained(repo, cache_dir=cache_dir)
        else:
            print(f"[ERROR] Unknown model type for diffusers: {model_name}")
            return False

        print(f"[OK] Downloaded and cached to {cache_dir}")
        return True

    except ImportError:
        print("[ERROR] diffusers not installed. Run: pip install diffusers[torch]")
        return False
    except Exception as e:
        print(f"[ERROR] {e}")
        return False


def verify_download(local_dir: str, model_name: str) -> bool:
    """Verify downloaded files are complete."""
    expected = MODEL_REPOS[model_name]["files"]

    print(f"[VERIFY] Checking {local_dir}...")

    for f in expected:
        path = Path(local_dir) / f
        if not path.exists():
            print(f"[WARN] Missing: {f}")
            return False
        else:
            size = path.stat().st_size / (1024**3)  # GB
            print(f"  ✓ {f} ({size:.2f} GB)")

    print(f"[OK] All expected files present.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download model weights for Hyphal-Dream")
    parser.add_argument("--model", type=str, required=True,
                        choices=list(MODEL_REPOS.keys()) + ["all"],
                        help="Model to download")
    parser.add_argument("--method", type=str, default="huggingface",
                        choices=["huggingface", "modelscope", "diffusers"],
                        help="Download method")
    parser.add_argument("--output", type=str, default="./models",
                        help="Output directory")
    parser.add_argument("--token", type=str, default=None,
                        help="HuggingFace token (for gated models)")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    models_to_download = list(MODEL_REPOS.keys()) if args.model == "all" else [args.model]

    for model_name in models_to_download:
        print(f"\n{'='*60}")
        print(f"Downloading: {model_name}")
        print(f"{'='*60}")

        local_dir = os.path.join(args.output, model_name)
        os.makedirs(local_dir, exist_ok=True)

        success = False

        if args.method == "huggingface":
            success = download_huggingface(model_name, local_dir, args.token)
        elif args.method == "modelscope":
            success = download_modelscope(model_name, local_dir)
        elif args.method == "diffusers":
            success = download_diffusers(model_name, local_dir)

        if success:
            verify_download(local_dir, model_name)
            print(f"[OK] {model_name} ready at {local_dir}")
        else:
            print(f"[FAIL] {model_name} download failed")
            sys.exit(1)

    print(f"\n{'='*60}")
    print("All downloads complete!")
    print(f"Models stored in: {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
