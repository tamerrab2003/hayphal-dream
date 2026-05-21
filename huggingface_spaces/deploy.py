#!/usr/bin/env python3
"""
Deploy Hyphal-Dream to HuggingFace Spaces using Python API.
Avoids git authentication issues.
"""
import os
import sys
from pathlib import Path

def deploy():
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[INFO] Installing huggingface_hub...")
        os.system("pip install -U huggingface_hub")
        from huggingface_hub import HfApi

    # Check if we're in the right directory
    if not Path("app.py").exists():
        print("[ERROR] Run this script from the huggingface_spaces/ directory")
        sys.exit(1)

    space_name = os.environ.get("HF_SPACE", "tamerrab2003/hyphal-dream")

    print(f"🌿 Deploying to HuggingFace Spaces: {space_name}")

    api = HfApi()

    # Upload all files in current directory
    print("[INFO] Uploading files...")
    api.upload_folder(
        folder_path=".",
        repo_id=space_name,
        repo_type="space",
        commit_message="Deploy Hyphal-Dream v4.0",
        commit_description="Bio-inspired video generation with retrieval + sparse diffusion",
    )

    print(f"\n✅ Deployed successfully!")
    print(f"URL: https://huggingface.co/spaces/{space_name}")
    print(f"\nNote: First build takes ~10-15 minutes")

if __name__ == "__main__":
    deploy()
