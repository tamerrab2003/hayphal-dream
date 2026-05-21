"""
Core dataclasses for Hyphal-Dream.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import numpy as np


class GeneType(Enum):
    TEMPORAL = "temporal"
    SPATIAL = "spatial"
    CHROMATIC = "chromatic"
    MOTION = "motion"


class QualityDimension(Enum):
    TEMPORAL_COHERENCE = "temporal_coherence"
    STRUCTURAL_INTEGRITY = "structural_integrity"
    COLOR_FIDELITY = "color_fidelity"
    MOTION_SMOOTHNESS = "motion_smoothness"
    TEXT_ALIGNMENT = "text_alignment"
    AESTHETIC_SCORE = "aesthetic_score"


@dataclass
class Fragment:
    """A video fragment stored in Memory Palace."""
    id: str
    embedding: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_path: Optional[str] = None
    frame_range: Optional[Tuple[int, int]] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class Gene:
    """A genetic unit for recombination."""
    gene_type: GeneType
    data: np.ndarray
    fitness: float = 0.0
    generation: int = 0
    parents: List[str] = field(default_factory=list)


@dataclass
class DreamScript:
    """Parsed prompt into structured dream script."""
    raw_prompt: str
    scenes: List[Dict[str, Any]] = field(default_factory=list)
    style_tags: List[str] = field(default_factory=list)
    motion_tags: List[str] = field(default_factory=list)
    duration_estimate: float = 5.0


@dataclass
class QualityReport:
    """Quality evaluation result."""
    overall_score: float = 0.0
    dimensions: Dict[QualityDimension, float] = field(default_factory=dict)
    passed: bool = False
    fallback_triggered: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationConfig:
    """Configuration for video generation."""
    model_name: str = "wan_t2v_1.3b"
    quantization: Optional[str] = None  # "int8", "int4"
    num_frames: int = 81
    height: int = 480
    width: int = 480
    guidance_scale: float = 5.0
    num_inference_steps: int = 50
    seed: Optional[int] = None
    use_memory_palace: bool = True
    use_sparse_diffusion: bool = True
    quality_threshold: float = 0.7
    device: str = "cuda"
    dtype: str = "bfloat16"
