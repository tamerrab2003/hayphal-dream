"""
HuggingFace Spaces app for Hyphal-Dream.
Optimized for ZeroGPU free tier (3.5 min/day GPU quota).

Deploy: git push to HuggingFace Space with ZeroGPU enabled
"""
import gradio as gr
import torch
import numpy as np
from pathlib import Path
import tempfile

# We use a lazy loading approach to minimize GPU time
_dream = None
_model_loaded = False

def get_dream():
    global _dream, _model_loaded
    if _dream is None:
        try:
            from hyphal_dream import HyphalDream
            # Use int8 to minimize VRAM for free tier
            _dream = HyphalDream(
                model_name="wan_t2v_1.3b",
                quantization="int8_torchao",
                device="cuda" if torch.cuda.is_available() else "cpu",
                quality_threshold=0.6,  # Slightly lower for speed
            )
            _model_loaded = True
        except Exception as e:
            print(f"[ERROR] Could not load model: {e}")
            _model_loaded = False
    return _dream


def generate_video(prompt, num_frames, height, width, guidance, steps, seed, use_mp, use_sparse):
    """Generate video with error handling."""
    if not _model_loaded:
        return None, "Model not loaded. Check logs."

    try:
        dream = get_dream()

        output_path = tempfile.mktemp(suffix=".mp4")

        frames = dream.generate(
            prompt=prompt,
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
            guidance_scale=float(guidance),
            num_inference_steps=int(steps),
            seed=int(seed) if seed >= 0 else None,
            output_path=output_path,
        )

        status = dream.get_status()
        info = "Model: " + status['model_name'] + " | Quality: " + str(dream.quality_threshold) + " | Device: " + status['device']

        return output_path, info

    except Exception as e:
        return None, f"Error: {str(e)}"


def get_status():
    """Get system status."""
    try:
        dream = get_dream()
        status = dream.get_status()
        return "Model: " + status['model_name'] + "
Loaded: " + str(status['model_loaded']) + "
Device: " + status['device'] + "
Quantization: " + str(status['quantization']) + "
Memory Palace: " + str(status['memory_palace_size']) + " fragments"
    except Exception as e:
        return f"Error: {e}"


# Create Gradio interface
with gr.Blocks(title="Hyphal-Dream Video Generator") as demo:
    gr.Markdown("# 🌿 Hyphal-Dream Video Generator")
    gr.Markdown("Bio-inspired video generation with retrieval + sparse diffusion")
    gr.Markdown("*Free tier: 3.5 min GPU/day | PRO: 25 min/day*")

    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Prompt",
                value="a beautiful sunset over the ocean, cinematic",
                lines=3
            )

            with gr.Row():
                num_frames = gr.Slider(17, 81, value=33, step=4, label="Frames (4k+1)")
                height = gr.Dropdown([256, 480, 720], value=480, label="Height")

            with gr.Row():
                width = gr.Dropdown([256, 480, 720], value=480, label="Width")
                guidance = gr.Slider(1.0, 20.0, value=5.0, step=0.1, label="Guidance")

            with gr.Row():
                steps = gr.Slider(10, 100, value=30, step=1, label="Steps")
                seed = gr.Number(value=-1, label="Seed (-1=random)")

            with gr.Row():
                use_mp = gr.Checkbox(value=False, label="Memory Palace (needs training)")
                use_sparse = gr.Checkbox(value=True, label="Sparse Diffusion")

            generate_btn = gr.Button("Generate Video", variant="primary")
            status_btn = gr.Button("Check Status")

        with gr.Column(scale=2):
            video_output = gr.Video(label="Generated Video")
            info_output = gr.Textbox(label="Status", lines=3)

    gr.Markdown("### Tips for free tier:")
    gr.Markdown("- Use **17-33 frames** for faster generation")
    gr.Markdown("- **30 steps** balances quality and speed")
    gr.Markdown("- **480p** resolution is sufficient for testing")
    gr.Markdown("- Each generation uses ~1-2 min of GPU quota")

    generate_btn.click(
        fn=generate_video,
        inputs=[prompt, num_frames, height, width, guidance, steps, seed, use_mp, use_sparse],
        outputs=[video_output, info_output]
    )

    status_btn.click(
        fn=get_status,
        inputs=[],
        outputs=[info_output]
    )

# Initialize model on startup (but don't block)
import threading
def init_model():
    get_dream()

threading.Thread(target=init_model, daemon=True).start()

if __name__ == "__main__":
    demo.launch()
