"""
Dream Renderer: Final composition, temporal smoothing, and color grading.
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Any
from pathlib import Path


class DreamRenderer:
    """
    Post-processing renderer for video output.

    Features:
    - Temporal smoothing (reduce flicker)
    - Color grading (LUTs, curves)
    - Composition (overlay, blending)
    - Output encoding (H.264, HEVC, WebM)
    """

    def __init__(self, device: str = "cuda"):
        self.device = device

    def temporal_smooth(self, frames: torch.Tensor, window_size: int = 3) -> torch.Tensor:
        """
        Apply temporal smoothing to reduce flicker.
        Input: [T, C, H, W]
        Output: [T, C, H, W]
        """
        if frames.dim() != 4:
            raise ValueError(f"Expected 4D input [T, C, H, W], got {frames.dim()}D")
        
        T, C, H, W = frames.shape
        
        # Don't add batch dimension — operate directly on [T, C, H, W]
        # Reshape to [1, C, T, H, W] for conv3d
        frames_5d = frames.unsqueeze(0)  # [1, C, T, H, W]
        
        # Gaussian temporal kernel
        kernel = self._gaussian_kernel(window_size).to(frames.device)
        kernel = kernel.view(1, 1, window_size, 1, 1)
        
        # Pad temporally
        pad = window_size // 2
        padded = F.pad(frames_5d, (0, 0, 0, 0, pad, pad), mode='replicate')
        
        # Convolve along temporal dimension
        smoothed = F.conv3d(padded, kernel.expand(C, 1, window_size, 1, 1),
                            groups=C, padding=0)
        
        # Remove batch dimension, return [T, C, H, W]
        return smoothed.squeeze(0)

    def _gaussian_kernel(self, size: int, sigma: float = 1.0) -> torch.Tensor:
        """Create 1D Gaussian kernel."""
        x = torch.arange(size).float() - size // 2
        kernel = torch.exp(-x**2 / (2 * sigma**2))
        return kernel / kernel.sum()

    def color_grade(self, frames: torch.Tensor,
                    style: str = "natural") -> torch.Tensor:
        """
        Apply color grading.

        Args:
            frames: [..., C, H, W]
            style: "natural", "cinematic", "vintage", "cyberpunk"

        Returns:
            Color-graded frames
        """
        if style == "natural":
            return frames

        # Simple LUT-like transformations
        if style == "cinematic":
            # Lift blacks, compress highlights, slight teal-orange
            frames = frames * 0.9 + 0.05
            frames = torch.clamp(frames, 0, 1)
            # Slight color shift
            if frames.shape[-3] == 3:
                frames[..., 0, :, :] *= 1.05  # Red boost
                frames[..., 2, :, :] *= 1.02  # Blue boost

        elif style == "vintage":
            # Sepia-like
            if frames.shape[-3] == 3:
                r = frames[..., 0, :, :]
                g = frames[..., 1, :, :]
                b = frames[..., 2, :, :]
                frames[..., 0, :, :] = 0.393 * r + 0.769 * g + 0.189 * b
                frames[..., 1, :, :] = 0.349 * r + 0.686 * g + 0.168 * b
                frames[..., 2, :, :] = 0.272 * r + 0.534 * g + 0.131 * b
                frames = torch.clamp(frames, 0, 1)

        elif style == "cyberpunk":
            # High contrast, neon
            frames = torch.pow(frames, 0.8)  # Gamma
            if frames.shape[-3] == 3:
                frames[..., 0, :, :] *= 1.2  # Magenta boost
                frames[..., 2, :, :] *= 1.3  # Cyan boost
                frames = torch.clamp(frames, 0, 1)

        return frames

    def compose(self, background: torch.Tensor,
                foreground: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None,
                blend_mode: str = "normal") -> torch.Tensor:
        """
        Compose foreground over background with mask.

        Args:
            background: Background frames
            foreground: Foreground frames (optional)
            mask: Alpha mask [0-1]
            blend_mode: "normal", "screen", "multiply", "overlay"

        Returns:
            Composed frames
        """
        if foreground is None or mask is None:
            return background

        if blend_mode == "normal":
            return mask * foreground + (1 - mask) * background
        elif blend_mode == "screen":
            return 1 - (1 - background) * (1 - foreground * mask)
        elif blend_mode == "multiply":
            return background * (1 - mask + foreground * mask)
        elif blend_mode == "overlay":
            # Simple overlay: if bg < 0.5, multiply; else screen
            result = torch.where(background < 0.5,
                               2 * background * (foreground * mask),
                               1 - 2 * (1 - background) * (1 - foreground * mask))
            return result
        else:
            return mask * foreground + (1 - mask) * background

    def encode_video(self, frames: np.ndarray, output_path: str,
                     fps: int = 16, codec: str = "libx264",
                     quality: int = 23) -> str:
        """
        Encode frames to video file.

        Args:
            frames: [T, H, W, C] uint8 or float [0-1]
            output_path: Output file path
            fps: Frames per second
            codec: Video codec
            quality: CRF quality (lower = better, 18-28 typical)

        Returns:
            Path to output file
        """
        try:
            import imageio
            import imageio_ffmpeg

            # Convert to uint8 if needed
            if frames.dtype != np.uint8:
                frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)

            writer = imageio.get_writer(
                output_path,
                fps=fps,
                codec=codec,
                quality=quality,
                pixelformat="yuv420p",
            )

            for frame in frames:
                writer.append_data(frame)

            writer.close()
            print(f"[OK] Video saved to {output_path}")
            return output_path

        except ImportError:
            # Fallback: save as image sequence
            output_dir = Path(output_path).parent / Path(output_path).stem
            output_dir.mkdir(parents=True, exist_ok=True)

            if frames.dtype != np.uint8:
                frames = (np.clip(frames, 0, 1) * 255).astype(np.uint8)

            for i, frame in enumerate(frames):
                from PIL import Image
                img = Image.fromarray(frame)
                img.save(output_dir / f"frame_{i:04d}.png")

            print(f"[OK] Frame sequence saved to {output_dir}")
            return str(output_dir)

    def render(self, frames: torch.Tensor, config: Dict[str, Any]) -> np.ndarray:
        """
        Full render pipeline: smooth -> grade -> encode.

        Args:
            frames: Raw generated frames [T, C, H, W]
            config: Render configuration

        Returns:
            Final video as numpy array [T, H, W, C]
        """
        # Temporal smoothing
        if config.get("temporal_smooth", True):
            frames = self.temporal_smooth(frames, window_size=config.get("smooth_window", 3))

        # Color grading
        style = config.get("color_style", "natural")
        frames = self.color_grade(frames, style=style)

        # Convert to numpy [T, H, W, C]
        frames = frames.cpu().numpy()
        if frames.shape[1] == 3:  # [T, C, H, W]
            frames = np.transpose(frames, (0, 2, 3, 1))

        return frames
