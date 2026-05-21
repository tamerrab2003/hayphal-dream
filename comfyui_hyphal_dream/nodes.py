"""
ComfyUI custom nodes for Hyphal-Dream.
"""
import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add hyphal_dream to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hyphal_dream import HyphalDream
from hyphal_dream.types import GenerationConfig


class HyphalDreamLoader:
    """Load Hyphal-Dream model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (["wan_t2v_1.3b", "wan_t2v_14b", "cogvideox_5b", "hunyuanvideo"],),
                "quantization": (["none", "int8", "int4"],),
                "device": (["cuda", "cpu"],),
            },
            "optional": {
                "memory_palace_path": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("HYPHAL_DREAM_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "HyphalDream"

    def load_model(self, model_name, quantization, device, memory_palace_path=""):
        quant = None if quantization == "none" else quantization
        path = memory_palace_path if memory_palace_path else None

        dream = HyphalDream(
            model_name=model_name,
            quantization=quant,
            memory_palace_path=path,
            device=device,
        )
        return (dream,)


class HyphalDreamGenerate:
    """Generate video with Hyphal-Dream."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("HYPHAL_DREAM_MODEL",),
                "prompt": ("STRING", {"multiline": True, "default": "a beautiful sunset over the ocean"}),
                "num_frames": ("INT", {"default": 81, "min": 1, "max": 257}),
                "height": ("INT", {"default": 480, "min": 256, "max": 1024, "step": 64}),
                "width": ("INT", {"default": 480, "min": 256, "max": 1024, "step": 64}),
                "guidance_scale": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.1}),
                "num_steps": ("INT", {"default": 50, "min": 1, "max": 100}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xffffffffffffffff}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "quality_report")
    FUNCTION = "generate"
    CATEGORY = "HyphalDream"

    def generate(self, model, prompt, num_frames, height, width, guidance_scale, num_steps, seed):
        dream = model

        if seed == -1:
            seed = None

        frames = dream.generate(
            prompt=prompt,
            num_frames=num_frames,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=num_steps,
            seed=seed,
        )

        # Convert numpy [T, H, W, C] to ComfyUI format [T, H, W, C] float
        frames_tensor = torch.from_numpy(frames).float() / 255.0

        # Quality report as JSON string
        status = dream.get_status()
        report = f"Model: {status['model_name']} | Palace: {status['memory_palace_size']} fragments"

        return (frames_tensor, report)


class HyphalDreamVideoOutput:
    """Save video output."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "hyphal_dream"}),
                "fps": ("FLOAT", {"default": 16.0, "min": 1.0, "max": 60.0}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filepath",)
    FUNCTION = "save_video"
    CATEGORY = "HyphalDream"
    OUTPUT_NODE = True

    def save_video(self, frames, filename_prefix, fps):
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)

        # Find unique filename
        counter = 1
        while True:
            path = output_dir / f"{filename_prefix}_{counter:04d}.mp4"
            if not path.exists():
                break
            counter += 1

        # Convert tensor to numpy
        if isinstance(frames, torch.Tensor):
            frames_np = (frames.cpu().numpy() * 255).astype(np.uint8)
        else:
            frames_np = frames

        # Save using imageio
        try:
            import imageio
            writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8)
            for frame in frames_np:
                writer.append_data(frame)
            writer.close()
        except ImportError:
            # Fallback: save frames as images
            frame_dir = path.parent / path.stem
            frame_dir.mkdir(exist_ok=True)
            for i, frame in enumerate(frames_np):
                from PIL import Image
                Image.fromarray(frame).save(frame_dir / f"frame_{i:04d}.png")
            path = frame_dir

        return (str(path),)


class HyphalDreamMemoryPalace:
    """Train Memory Palace from video directory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_dir": ("STRING", {"default": "./videos"}),
                "output_dir": ("STRING", {"default": "./data/indexes"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "train"
    CATEGORY = "HyphalDream"

    def train(self, video_dir, output_dir):
        from hyphal_dream.training.pipeline import TrainingPipeline

        pipeline = TrainingPipeline(
            video_dir=video_dir,
            output_dir=output_dir,
        )
        count = pipeline.process_videos()

        return (f"Processed {count} fragments. Saved to {output_dir}",)


# Node mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "HyphalDreamLoader": HyphalDreamLoader,
    "HyphalDreamGenerate": HyphalDreamGenerate,
    "HyphalDreamVideoOutput": HyphalDreamVideoOutput,
    "HyphalDreamMemoryPalace": HyphalDreamMemoryPalace,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HyphalDreamLoader": "HyphalDream Loader",
    "HyphalDreamGenerate": "HyphalDream Generate",
    "HyphalDreamVideoOutput": "HyphalDream Video Output",
    "HyphalDreamMemoryPalace": "HyphalDream Memory Palace",
}
