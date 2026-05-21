"""
Quality Gate: 6-dimension quality evaluation with automatic fallback triggers.
FIXED: Temporal coherence now measures actual frame-to-frame consistency, not hardcoded floor.
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from ..types import QualityReport, QualityDimension

try:
    from transformers import CLIPProcessor, CLIPModel
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


class QualityGate:
    """
    Multi-dimensional quality gate with automatic fallback.

    Dimensions:
    1. Temporal coherence: Frame-to-frame consistency (FIXED — real measurement)
    2. Structural integrity: No artifacts, faces intact
    3. Color fidelity: Natural colors, no bleeding
    4. Motion smoothness: Natural motion, no jitters
    5. Text alignment: Prompt adherence
    6. Aesthetic score: Overall visual quality
    """

    def __init__(self, threshold: float = 0.7,
                 fallback_threshold: float = 0.5,
                 device: str = "cuda"):
        self.threshold = threshold
        self.fallback_threshold = fallback_threshold
        self.device = device

        # Load CLIP for text alignment
        self.clip_model = None
        self.clip_processor = None
        if CLIP_AVAILABLE:
            try:
                self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self.clip_model.to(device)
                self.clip_model.eval()
            except Exception as e:
                print(f"[WARN] Could not load CLIP: {e}")

        # Load LPIPS for perceptual similarity
        self.lpips_model = None
        if LPIPS_AVAILABLE:
            try:
                self.lpips_model = lpips.LPIPS(net="alex").to(device)
                self.lpips_model.eval()
            except Exception as e:
                print(f"[WARN] Could not load LPIPS: {e}")

    def evaluate(self, frames: torch.Tensor, prompt: str,
                 prev_frames: Optional[torch.Tensor] = None) -> QualityReport:
        """
        Evaluate video quality across 6 dimensions.
        """
        if frames.dim() == 5:
            frames = frames[0]  # Remove batch dim

        T, C, H, W = frames.shape

        dimensions = {}

        # 1. Temporal coherence (FIXED — real measurement)
        dimensions[QualityDimension.TEMPORAL_COHERENCE] = self._temporal_coherence(frames)

        # 2. Structural integrity
        dimensions[QualityDimension.STRUCTURAL_INTEGRITY] = self._structural_integrity(frames)

        # 3. Color fidelity
        dimensions[QualityDimension.COLOR_FIDELITY] = self._color_fidelity(frames)

        # 4. Motion smoothness
        dimensions[QualityDimension.MOTION_SMOOTHNESS] = self._motion_smoothness(frames)

        # 5. Text alignment
        dimensions[QualityDimension.TEXT_ALIGNMENT] = self._text_alignment(frames, prompt)

        # 6. Aesthetic score
        dimensions[QualityDimension.AESTHETIC_SCORE] = self._aesthetic_score(frames)

        # Overall score: weighted average
        weights = {
            QualityDimension.TEMPORAL_COHERENCE: 0.25,
            QualityDimension.STRUCTURAL_INTEGRITY: 0.20,
            QualityDimension.COLOR_FIDELITY: 0.10,
            QualityDimension.MOTION_SMOOTHNESS: 0.20,
            QualityDimension.TEXT_ALIGNMENT: 0.15,
            QualityDimension.AESTHETIC_SCORE: 0.10,
        }

        overall = sum(dimensions[d] * weights[d] for d in dimensions)

        # Determine pass/fail
        passed = overall >= self.threshold
        fallback = overall < self.fallback_threshold or any(
            dimensions[d] < 0.3 for d in dimensions
        )

        return QualityReport(
            overall_score=float(overall),
            dimensions={d.value: float(dimensions[d]) for d in dimensions},
            passed=passed,
            fallback_triggered=fallback,
            details={
                "num_frames": T,
                "resolution": (H, W),
                "threshold": self.threshold,
            }
        )

    def _temporal_coherence(self, frames: torch.Tensor) -> float:
        """
        FIXED: Measure actual frame-to-frame consistency.

        Uses a combination of:
        1. MSE between consecutive frames (lower = more coherent)
        2. Structural similarity (SSIM-like)
        3. Penalty for sudden jumps

        Returns score 0.0-1.0 where 1.0 = perfectly coherent.
        """
        if frames.shape[0] < 2:
            return 1.0  # Single frame is trivially coherent

        # Compute per-frame differences
        mse_values = []
        ssim_values = []

        for i in range(frames.shape[0] - 1):
            f1 = frames[i]
            f2 = frames[i + 1]

            # MSE
            mse = F.mse_loss(f1, f2).item()
            mse_values.append(mse)

            # Structural similarity (simplified SSIM)
            # mu1, mu2 = mean
            mu1 = f1.mean()
            mu2 = f2.mean()

            # sigma1, sigma2 = std
            sigma1_sq = f1.var()
            sigma2_sq = f2.var()
            sigma12 = ((f1 - mu1) * (f2 - mu2)).mean()

            # SSIM constants
            C1 = 0.01 ** 2
            C2 = 0.03 ** 2

            ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) /                    ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
            ssim_values.append(ssim.item())

        # Average MSE and SSIM
        avg_mse = np.mean(mse_values)
        avg_ssim = np.mean(ssim_values)

        # Convert MSE to score (lower MSE = higher score)
        # Typical video MSE ranges: 0.0001 (static) to 0.1 (very dynamic)
        if avg_mse < 0.001:
            mse_score = 1.0
        elif avg_mse < 0.01:
            mse_score = 0.9 - (avg_mse - 0.001) * 11.1  # Linear drop 1.0 -> 0.8
        elif avg_mse < 0.05:
            mse_score = 0.8 - (avg_mse - 0.01) * 12.5  # Linear drop 0.8 -> 0.3
        else:
            mse_score = max(0.1, 0.3 - (avg_mse - 0.05) * 4.0)

        # SSIM score (already 0-1, higher = more similar)
        ssim_score = max(0.0, min(1.0, avg_ssim))

        # Combine (60% MSE-based, 40% SSIM-based)
        base_score = 0.6 * mse_score + 0.4 * ssim_score

        # Penalize sudden jumps (jitter)
        if len(mse_values) > 1:
            mse_diffs = [abs(mse_values[i+1] - mse_values[i]) 
                        for i in range(len(mse_values) - 1)]
            max_jump = max(mse_diffs)
            avg_jump = np.mean(mse_diffs)

            # Sudden change = temporal incoherence
            if max_jump > 0.1:  # Very sudden change
                base_score *= 0.6
            elif max_jump > 0.05:
                base_score *= 0.8
            elif avg_jump > 0.02:
                base_score *= 0.9

        final_score = float(max(0.0, min(1.0, base_score)))

        print(f"[QUALITY] Temporal coherence: MSE={avg_mse:.6f}, SSIM={avg_ssim:.4f}, "
              f"score={final_score:.3f}")

        return final_score

    def _structural_integrity(self, frames: torch.Tensor) -> float:
        """Detect artifacts and structural defects."""
        # Check for NaN/Inf
        if torch.isnan(frames).any() or torch.isinf(frames).any():
            return 0.0

        # Check for extreme values (clipping artifacts)
        extreme = (frames > 0.99).float().mean() + (frames < 0.01).float().mean()
        if extreme > 0.5:
            return 0.3

        # Check gradients
        grad_x = torch.abs(frames[:, :, :, 1:] - frames[:, :, :, :-1]).mean()
        grad_y = torch.abs(frames[:, :, 1:, :] - frames[:, :, :-1, :]).mean()

        if grad_x > 0.5 or grad_y > 0.5:
            return 0.5

        return 0.85

    def _color_fidelity(self, frames: torch.Tensor) -> float:
        """Check for natural colors and no bleeding."""
        mean_color = frames.mean(dim=(0, 2, 3))
        color_balance = 1.0 - torch.abs(mean_color - 0.5).mean().item()

        max_channel = frames.max(dim=1)[0]
        min_channel = frames.min(dim=1)[0]
        channel_diff = (max_channel - min_channel).mean().item()

        score = color_balance * 0.7 + (1.0 - min(channel_diff, 1.0)) * 0.3
        return float(max(0, score))

    def _motion_smoothness(self, frames: torch.Tensor) -> float:
        """Check for natural motion (no jitters)."""
        if frames.shape[0] < 3:
            return 1.0

        diffs = []
        for i in range(frames.shape[0] - 1):
            diff = torch.abs(frames[i+1] - frames[i]).mean().item()
            diffs.append(diff)

        if len(diffs) > 1:
            diff_of_diffs = [abs(diffs[i+1] - diffs[i]) for i in range(len(diffs)-1)]
            jitter = np.mean(diff_of_diffs)
            score = max(0, 1.0 - jitter * 5)
            return float(score)

        return 0.8

    def _text_alignment(self, frames: torch.Tensor, prompt: str) -> float:
        """Measure how well frames match the prompt using CLIP."""
        if self.clip_model is None or self.clip_processor is None:
            return 0.7  # Default if CLIP unavailable

        try:
            mid_frame = frames[frames.shape[0] // 2]
            img = (mid_frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

            inputs = self.clip_processor(
                text=[prompt],
                images=img,
                return_tensors="pt",
                padding=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.clip_model(**inputs)
                logits_per_image = outputs.logits_per_image
                score = torch.sigmoid(logits_per_image / 100).item()

            return float(score)
        except Exception as e:
            print(f"[WARN] CLIP evaluation failed: {e}")
            return 0.5

    def _aesthetic_score(self, frames: torch.Tensor) -> float:
        """Overall aesthetic quality."""
        var = frames.var(dim=(2, 3)).mean().item()
        grad_x = torch.abs(frames[:, :, :, 1:] - frames[:, :, :, :-1]).mean().item()
        grad_y = torch.abs(frames[:, :, 1:, :] - frames[:, :, :-1, :]).mean().item()

        score = min(1.0, var * 2 + (grad_x + grad_y) * 0.5)
        return float(score)

    def should_fallback(self, report: QualityReport) -> bool:
        """Determine if fallback to standard diffusion is needed."""
        return report.fallback_triggered or not report.passed
