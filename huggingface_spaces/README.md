---
title: Hyphal-Dream Video Generator
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.x
app_file: app.py
pinned: false
license: apache-2.0
---

# 🌿 Hyphal-Dream Video Generator

Bio-inspired video generation with retrieval-based synthesis, genetic recombination, and sparse diffusion.

## Features
- **Memory Palace**: Retrieve video fragments for faster generation
- **Sparse Diffusion**: Only denoise changed regions (5-10x speedup)
- **Quality Gate**: Automatic fallback to standard diffusion if quality < 0.7
- **Safety Filter**: Content moderation for generated videos

## Models Supported
- Wan 2.1 1.3B (~6GB VRAM)
- Wan 2.1 14B (~24GB VRAM)
- CogVideoX 5B (~19GB VRAM)
- HunyuanVideo (~24GB VRAM)

## Usage
1. Enter your prompt
2. Adjust frames, resolution, steps
3. Click "Generate Video"
4. Download or share the result

## Tips for Free Tier
- Use 17-33 frames for faster generation
- 30 steps balances quality and speed
- 480p resolution is sufficient for testing
- Each generation uses ~1-2 min of GPU quota
