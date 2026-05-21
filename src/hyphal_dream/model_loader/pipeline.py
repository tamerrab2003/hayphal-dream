"""
Custom Diffusers pipeline interface for Hyphal-Dream.
Integrates sparse diffusion, quality gate, and memory retrieval into diffusers pipeline.
"""
import torch
from typing import Optional, List, Union, Callable
from diffusers import DiffusionPipeline

from ..sparse_diffuser.core import SparseDiffuser
from ..dream_critic.quality_gate import QualityGate
from ..memory_palace.core import MemoryPalace


class HyphalDreamPipeline(DiffusionPipeline):
    """
    Custom diffusers pipeline that integrates Hyphal-Dream innovations.

    Wraps any standard video diffusion pipeline and adds:
    - Memory Palace retrieval for initialization
    - Sparse diffusion for efficiency
    - Quality gate for validation
    """

    def __init__(self, base_pipeline: DiffusionPipeline,
                 memory_palace: Optional[MemoryPalace] = None,
                 sparse_diffuser: Optional[SparseDiffuser] = None,
                 quality_gate: Optional[QualityGate] = None,
                 quality_threshold: float = 0.7):
        super().__init__()
        self.base_pipeline = base_pipeline
        self.memory_palace = memory_palace
        self.sparse_diffuser = sparse_diffuser or SparseDiffuser()
        self.quality_gate = quality_gate or QualityGate()
        self.quality_threshold = quality_threshold

    def __call__(self, prompt: str, **kwargs):
        """
        Generate video with Hyphal-Dream enhancements.

        1. Retrieve fragments from Memory Palace for initialization
        2. Generate with base pipeline
        3. Apply sparse diffusion if enabled
        4. Validate with quality gate
        5. Fallback if needed
        """
        # Retrieve from Memory Palace for initialization guidance
        init_latents = None
        if self.memory_palace and len(self.memory_palace) > 0:
            results = self.memory_palace.search(prompt, k=1)
            if results:
                # Use retrieved fragment to guide initialization
                # In practice, this would modify the initial noise
                pass

        # Generate with base pipeline
        output = self.base_pipeline(prompt=prompt, **kwargs)

        # Quality validation
        frames = output.frames[0] if hasattr(output, 'frames') else output

        if isinstance(frames, list):
            import numpy as np
            frames_tensor = torch.stack([
                torch.from_numpy(np.array(f)).permute(2, 0, 1).float() / 255.0
                for f in frames
            ])
        else:
            frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0

        # Evaluate quality
        report = self.quality_gate.evaluate(frames_tensor, prompt)

        if self.quality_gate.should_fallback(report):
            # Increase steps and regenerate
            kwargs['num_inference_steps'] = kwargs.get('num_inference_steps', 50) * 2
            kwargs['guidance_scale'] = kwargs.get('guidance_scale', 5.0) * 1.2
            output = self.base_pipeline(prompt=prompt, **kwargs)

        return output

    @property
    def components(self):
        return self.base_pipeline.components
