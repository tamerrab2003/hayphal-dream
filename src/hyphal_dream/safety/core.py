"""
Safety filtering for generated content.
"""
import torch
import numpy as np
from typing import List, Optional
from pathlib import Path

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class SafetyFilter:
    """
    Multi-layer safety filtering for video generation.

    Layers:
    1. Prompt filtering: Block harmful prompts
    2. Frame filtering: Detect NSFW frames
    3. Output filtering: Final safety check
    """

    BLOCKED_KEYWORDS = [
        "child", "minor", "underage", "csam", "cp",
        "violence", "gore", "torture", "terrorism",
        "hate speech", "racist", "nazi",
    ]

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.nsfw_detector = None

        if TRANSFORMERS_AVAILABLE:
            try:
                self.nsfw_detector = hf_pipeline(
                    "image-classification",
                    model="Falconsai/nsfw_image_detection",
                    device=device,
                )
            except Exception as e:
                print(f"[WARN] Could not load NSFW detector: {e}")

    def check_prompt(self, prompt: str) -> tuple[bool, str]:
        """
        Check if prompt is safe.

        Returns:
            (is_safe, reason)
        """
        prompt_lower = prompt.lower()

        for keyword in self.BLOCKED_KEYWORDS:
            if keyword in prompt_lower:
                return False, f"Blocked keyword detected: {keyword}"

        return True, ""

    def check_frames(self, frames: torch.Tensor,
                     threshold: float = 0.8) -> tuple[bool, List[int]]:
        """
        Check frames for NSFW content.

        Args:
            frames: [T, C, H, W]
            threshold: Detection threshold

        Returns:
            (is_safe, unsafe_frame_indices)
        """
        if self.nsfw_detector is None:
            return True, []

        unsafe_indices = []

        for i, frame in enumerate(frames):
            # Convert to PIL
            img = (frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

            try:
                from PIL import Image
                pil_img = Image.fromarray(img)
                result = self.nsfw_detector(pil_img)

                for r in result:
                    if r["label"] == "nsfw" and r["score"] > threshold:
                        unsafe_indices.append(i)
                        break
            except Exception:
                continue

        return len(unsafe_indices) == 0, unsafe_indices

    def filter_output(self, frames: torch.Tensor, prompt: str) -> tuple[Optional[torch.Tensor], str]:
        """
        Full safety pipeline.

        Returns:
            (filtered_frames or None, status_message)
        """
        # Check prompt
        safe, reason = self.check_prompt(prompt)
        if not safe:
            return None, f"PROMPT_BLOCKED: {reason}"

        # Check frames
        safe, unsafe_indices = self.check_frames(frames)
        if not safe:
            # Blur unsafe frames
            filtered = self._blur_frames(frames, unsafe_indices)
            return filtered, f"FRAMES_FILTERED: {len(unsafe_indices)} frames blurred"

        return frames, "SAFE"

    def _blur_frames(self, frames: torch.Tensor,
                     indices: List[int], kernel_size: int = 21) -> torch.Tensor:
        """Apply Gaussian blur to specified frames."""
        import torch.nn.functional as F

        result = frames.clone()
        for idx in indices:
            frame = result[idx:idx+1]
            # Simple box blur
            blurred = F.avg_pool2d(frame, kernel_size, stride=1, padding=kernel_size//2)
            result[idx] = blurred[0]

        return result
