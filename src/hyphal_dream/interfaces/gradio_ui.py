"""
Gradio web UI for Hyphal-Dream.
"""
import gradio as gr
import numpy as np
from pathlib import Path
import tempfile

from .. import HyphalDream


def create_ui():
    """Create Gradio interface."""

    # Global state
    dream_instances = {}

    def get_dream(model_name, quantization, device):
        key = f"{model_name}_{quantization}_{device}"
        if key not in dream_instances:
            dream_instances[key] = HyphalDream(
                model_name=model_name,
                quantization=None if quantization == "none" else quantization,
                device=device,
            )
        return dream_instances[key]

    def generate_video(prompt, model_name, quantization, device,
                       num_frames, height, width, guidance, steps, seed,
                       use_memory_palace, use_sparse, quality_threshold):
        try:
            dream = get_dream(model_name, quantization, device)

            # Update config
            dream.config.use_memory_palace = use_memory_palace
            dream.config.use_sparse_diffusion = use_sparse
            dream.quality_threshold = quality_threshold

            output_path = tempfile.mktemp(suffix=".mp4")

            frames = dream.generate(
                prompt=prompt,
                num_frames=num_frames,
                height=height,
                width=width,
                guidance_scale=guidance,
                num_inference_steps=steps,
                seed=seed if seed >= 0 else None,
                output_path=output_path,
            )

            status = dream.get_status()
            info = f"Model: {status['model_name']} | "                    f"Palace: {status['memory_palace_size']} fragments | "                    f"Device: {status['device']}"

            return output_path, info, "Success"
        except Exception as e:
            return None, str(e), "Error"

    def get_system_status(model_name, quantization, device):
        try:
            dream = get_dream(model_name, quantization, device)
            status = dream.get_status()
            return json.dumps(status, indent=2)
        except Exception as e:
            return str(e)

    with gr.Blocks(title="Hyphal-Dream Video Generator") as demo:
        gr.Markdown("# 🌿 Hyphal-Dream: Bio-Inspired Video Generation")
        gr.Markdown("Retrieval-based synthesis + Genetic recombination + Sparse diffusion")

        with gr.Row():
            with gr.Column(scale=1):
                # Model settings
                gr.Markdown("### Model Settings")
                model_name = gr.Dropdown(
                    choices=["wan_t2v_1.3b", "wan_t2v_14b", "cogvideox_5b", "hunyuanvideo"],
                    value="wan_t2v_1.3b",
                    label="Model"
                )
                quantization = gr.Dropdown(
                    choices=["none", "int8", "int4"],
                    value="none",
                    label="Quantization"
                )
                device = gr.Dropdown(
                    choices=["cuda", "cpu"],
                    value="cuda",
                    label="Device"
                )

                # Generation settings
                gr.Markdown("### Generation Settings")
                prompt = gr.Textbox(
                    label="Prompt",
                    value="a beautiful sunset over the ocean, cinematic",
                    lines=3
                )
                num_frames = gr.Slider(1, 257, value=81, step=1, label="Frames")
                height = gr.Slider(256, 1024, value=480, step=64, label="Height")
                width = gr.Slider(256, 1024, value=480, step=64, label="Width")
                guidance = gr.Slider(1.0, 20.0, value=5.0, step=0.1, label="Guidance Scale")
                steps = gr.Slider(1, 100, value=50, step=1, label="Steps")
                seed = gr.Number(value=-1, label="Seed (-1 for random)")

                # Hyphal-Dream features
                gr.Markdown("### Hyphal-Dream Features")
                use_memory = gr.Checkbox(value=True, label="Use Memory Palace")
                use_sparse = gr.Checkbox(value=True, label="Use Sparse Diffusion")
                quality_threshold = gr.Slider(0.0, 1.0, value=0.7, step=0.05, label="Quality Threshold")

                generate_btn = gr.Button("Generate Video", variant="primary")

            with gr.Column(scale=2):
                # Output
                gr.Markdown("### Output")
                video_output = gr.Video(label="Generated Video")
                info_output = gr.Textbox(label="Info", lines=2)
                status_output = gr.Textbox(label="Status", lines=1)

                # System status
                gr.Markdown("### System Status")
                status_btn = gr.Button("Check Status")
                status_text = gr.Textbox(label="Status JSON", lines=10)

        # Events
        generate_btn.click(
            fn=generate_video,
            inputs=[prompt, model_name, quantization, device,
                    num_frames, height, width, guidance, steps, seed,
                    use_memory, use_sparse, quality_threshold],
            outputs=[video_output, info_output, status_output]
        )

        status_btn.click(
            fn=get_system_status,
            inputs=[model_name, quantization, device],
            outputs=[status_text]
        )

    return demo


def launch_ui(share: bool = False, port: int = 7860):
    """Launch Gradio UI."""
    demo = create_ui()
    demo.launch(share=share, server_port=port)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    launch_ui(share=args.share, port=args.port)
