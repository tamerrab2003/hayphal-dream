"""
Sparse Diffuser: Denoise only changed regions using optical flow masking.
Falls back to gradient-based change detection if RAFT unavailable.
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Tuple, List

try:
    import torchvision
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False

try:
    from raft import RAFT
    from raft.utils.utils import InputPadder
    RAFT_AVAILABLE = False  # Set to True if RAFT installed
except ImportError:
    RAFT_AVAILABLE = False


class SparseDiffuser:
    """
    Sparse diffusion that only denoises changed regions between frames.

    Strategy:
    1. Compute optical flow between consecutive frames
    2. Generate change mask (motion + appearance differences)
    3. Apply full diffusion only in masked regions
    4. Copy unchanged regions from previous frame

    Fallback: Gradient-based change detection if RAFT unavailable.
    """

    def __init__(self, change_threshold: float = 0.15,
                 flow_model_path: Optional[str] = None,
                 device: str = "cuda"):
        self.change_threshold = change_threshold
        self.device = device
        self.flow_model = None

        # Try to load RAFT
        if RAFT_AVAILABLE and flow_model_path:
            self.flow_model = self._load_raft(flow_model_path)

    def _load_raft(self, model_path: str):
        """Load RAFT optical flow model."""
        try:
            from raft import RAFT
            args = type('Args', (), {
                'model': model_path,
                'small': False,
                'mixed_precision': True,
                'alternate_corr': False,
            })()
            model = torch.nn.DataParallel(RAFT(args))
            model.load_state_dict(torch.load(model_path))
            model = model.module
            model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            print(f"[WARN] Could not load RAFT: {e}")
            return None

    def compute_change_mask(self, frame_t: torch.Tensor,
                            frame_t1: torch.Tensor,
                            use_flow: bool = True) -> torch.Tensor:
        """
        Compute binary mask of changed regions between two frames.

        Args:
            frame_t: Previous frame [B, C, H, W]
            frame_t1: Current frame [B, C, H, W]
            use_flow: Try optical flow first

        Returns:
            Binary mask [B, 1, H, W] where 1 = changed, 0 = unchanged
        """
        if use_flow and self.flow_model is not None:
            mask = self._flow_based_mask(frame_t, frame_t1)
        else:
            mask = self._gradient_based_mask(frame_t, frame_t1)

        # Dilate mask slightly to include transition zones
        mask = self._dilate_mask(mask, kernel_size=5)

        return mask

    def _flow_based_mask(self, frame_t: torch.Tensor,
                         frame_t1: torch.Tensor) -> torch.Tensor:
        """Use RAFT optical flow to find motion regions."""
        with torch.no_grad():
            # RAFT expects [B, 3, H, W]
            padder = InputPadder(frame_t.shape)
            f1, f2 = padder.pad(frame_t, frame_t1)

            _, flow = self.flow_model(f1, f2, iters=12, test_mode=True)
            flow = padder.unpad(flow)

            # Flow magnitude
            flow_mag = torch.sqrt(flow[:, 0]**2 + flow[:, 1]**2)

            # Also check appearance difference
            appearance_diff = torch.abs(frame_t - frame_t1).mean(dim=1, keepdim=True)

            # Combine: motion OR appearance change
            motion_mask = (flow_mag > self.change_threshold).float().unsqueeze(1)
            appearance_mask = (appearance_diff > self.change_threshold).float()

            mask = torch.clamp(motion_mask + appearance_mask, 0, 1)

        return mask

    def _gradient_based_mask(self, frame_t: torch.Tensor,
                             frame_t1: torch.Tensor) -> torch.Tensor:
        """Fallback: Use gradient magnitude to detect changes."""
        # Appearance difference
        diff = torch.abs(frame_t - frame_t1).mean(dim=1, keepdim=True)

        # Gradient magnitude (Sobel-like)
        if TORCHVISION_AVAILABLE:
            from torchvision.transforms.functional import rgb_to_grayscale
            gray_t = rgb_to_grayscale(frame_t)
            gray_t1 = rgb_to_grayscale(frame_t1)
        else:
            gray_t = frame_t.mean(dim=1, keepdim=True)
            gray_t1 = frame_t1.mean(dim=1, keepdim=True)

        # Simple gradient
        grad_x = torch.abs(gray_t1[:, :, :, 1:] - gray_t1[:, :, :, :-1])
        grad_y = torch.abs(gray_t1[:, :, 1:, :] - gray_t1[:, :, :-1, :])

        # Pad to match
        grad_x = F.pad(grad_x, (0, 1, 0, 0))
        grad_y = F.pad(grad_y, (0, 0, 0, 1))

        grad_mag = grad_x + grad_y

        # Combine
        combined = diff + grad_mag * 0.5
        mask = (combined > self.change_threshold).float()

        return mask

    def _dilate_mask(self, mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        """Dilate mask to include transition zones."""
        # Simple max pooling as dilation
        return F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=kernel_size//2)

    def sparse_denoise_step(self, latents: torch.Tensor,
                            prev_latents: torch.Tensor,
                            model_output: torch.Tensor,
                            timestep: int,
                            mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply denoising only in masked (changed) regions.

        Args:
            latents: Current noisy latents [B, C, F, H, W] or [B, C, H, W]
            prev_latents: Previous frame latents
            model_output: Model prediction
            timestep: Current timestep
            mask: Change mask (computed if None)

        Returns:
            Updated latents
        """
        if mask is None:
            # Compute mask from latents
            if latents.dim() == 5:
                # Video latents [B, C, F, H, W]
                # Compare first and last frame of the chunk
                mask = self.compute_change_mask(
                    latents[:, :, 0], prev_latents[:, :, 0]
                )
            else:
                mask = self.compute_change_mask(latents, prev_latents)

        # Standard DDPM step
        # latents = latents - model_output * step_size (simplified)
        # In practice, use the scheduler's step function

        # Apply only in masked regions
        # Unchanged regions: keep previous latents
        # Changed regions: apply denoising
        updated = mask * (latents - model_output * 0.1) + (1 - mask) * prev_latents

        return updated

    def create_sparse_timesteps(self, total_steps: int,
                                keyframe_interval: int = 8) -> List[int]:
        """
        Create sparse timestep schedule: full steps at keyframes,
        minimal steps between.
        """
        timesteps = []
        for i in range(total_steps):
            if i % keyframe_interval == 0:
                # Full denoising at keyframes
                timesteps.extend([i] * 3)  # Multiple iterations
            else:
                # Single step between keyframes
                timesteps.append(i)

        return timesteps
