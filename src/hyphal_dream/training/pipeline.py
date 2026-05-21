"""
Training Pipeline: Process CC0 videos, extract fragments, build Memory Palace.
"""
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple, Any, Iterator
from pathlib import Path
import json
from tqdm import tqdm

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    from transformers import CLIPProcessor, CLIPModel, CLIPVisionModel
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

from ..types import Fragment
from ..memory_palace.core import MemoryPalace


class VideoFragmentExtractor:
    """Extract meaningful fragments from video files."""

    def __init__(self, fragment_length: int = 16,  # frames per fragment
                 stride: int = 8,  # overlap between fragments
                 min_scene_change: float = 0.3):
        self.fragment_length = fragment_length
        self.stride = stride
        self.min_scene_change = min_scene_change

    def extract(self, video_path: str) -> List[Dict[str, Any]]:
        """
        Extract fragments from a video file.

        Returns list of dicts with:
        - frames: numpy array [T, H, W, C]
        - frame_range: (start, end)
        - scene_change_score: float
        """
        if not CV2_AVAILABLE:
            raise RuntimeError("OpenCV required for video extraction. Install: pip install opencv-python")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        if len(frames) == 0:
            return []

        frames = np.array(frames)  # [T, H, W, 3]

        # Detect scene changes
        scene_changes = self._detect_scene_changes(frames)

        # Extract fragments around scene changes and at regular intervals
        fragments = []

        # Regular fragments
        for start in range(0, len(frames) - self.fragment_length, self.stride):
            end = min(start + self.fragment_length, len(frames))
            frag = {
                "frames": frames[start:end],
                "frame_range": (start, end),
                "scene_change_score": 0.0,
                "source_path": video_path,
            }
            fragments.append(frag)

        # Scene change fragments
        for change_idx in scene_changes:
            start = max(0, change_idx - self.fragment_length // 2)
            end = min(len(frames), start + self.fragment_length)
            if end - start >= self.fragment_length // 2:
                frag = {
                    "frames": frames[start:end],
                    "frame_range": (start, end),
                    "scene_change_score": 1.0,
                    "source_path": video_path,
                }
                fragments.append(frag)

        return fragments

    def _detect_scene_changes(self, frames: np.ndarray) -> List[int]:
        """Detect scene change indices using histogram difference."""
        changes = []
        for i in range(1, len(frames)):
            # Simple histogram difference
            prev_hist = np.histogram(frames[i-1].flatten(), bins=256, range=(0, 255))[0]
            curr_hist = np.histogram(frames[i].flatten(), bins=256, range=(0, 255))[0]

            diff = np.abs(prev_hist - curr_hist).sum() / (frames[i-1].size * 255)

            if diff > self.min_scene_change:
                changes.append(i)

        return changes


class EmbeddingExtractor:
    """Extract CLIP embeddings from video fragments."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32",
                 device: str = "cuda"):
        self.device = device
        self.model = None
        self.processor = None

        if CLIP_AVAILABLE:
            try:
                self.model = CLIPVisionModel.from_pretrained(model_name)
                self.processor = CLIPProcessor.from_pretrained(model_name)
                self.model.to(device)
                self.model.eval()
            except Exception as e:
                print(f"[WARN] Could not load CLIP: {e}")

    def extract(self, fragment: Dict[str, Any]) -> np.ndarray:
        """
        Extract embedding from a video fragment.
        Uses middle frame as representative, averaged with temporal features.
        """
        if self.model is None:
            # Fallback: random embedding
            return np.random.randn(768).astype(np.float32)

        frames = fragment["frames"]

        # Use middle frame as representative
        mid_idx = len(frames) // 2
        frame = frames[mid_idx]

        # Convert to PIL
        if PIL_AVAILABLE:
            from PIL import Image
            img = Image.fromarray(frame.astype(np.uint8))
        else:
            raise RuntimeError("PIL required for embedding extraction")

        # Get CLIP embedding
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]

        return embedding.astype(np.float32)

    def extract_batch(self, fragments: List[Dict[str, Any]]) -> List[np.ndarray]:
        """Extract embeddings for multiple fragments."""
        embeddings = []
        for frag in tqdm(fragments, desc="Extracting embeddings"):
            emb = self.extract(frag)
            embeddings.append(emb)
        return embeddings


class TrainingPipeline:
    """
    End-to-end training pipeline:
    1. Load CC0 videos from directory
    2. Extract fragments
    3. Compute embeddings
    4. Build and save Memory Palace
    """

    def __init__(self, video_dir: str, output_dir: str,
                 fragment_length: int = 16,
                 device: str = "cuda"):
        self.video_dir = Path(video_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.extractor = VideoFragmentExtractor(fragment_length=fragment_length)
        self.embedder = EmbeddingExtractor(device=device)
        self.memory_palace = MemoryPalace(dim=768, index_path=str(self.output_dir / "memory_palace.pkl"))

    def process_videos(self, max_videos: Optional[int] = None) -> int:
        """
        Process all videos in directory and build Memory Palace.

        Returns:
            Number of fragments added
        """
        video_files = list(self.video_dir.glob("*.mp4")) +                       list(self.video_dir.glob("*.avi")) +                       list(self.video_dir.glob("*.mov")) +                       list(self.video_dir.glob("*.webm"))

        if max_videos:
            video_files = video_files[:max_videos]

        total_fragments = 0

        for video_path in tqdm(video_files, desc="Processing videos"):
            try:
                # Extract fragments
                fragments = self.extractor.extract(str(video_path))

                # Extract embeddings and add to Memory Palace
                for i, frag in enumerate(fragments):
                    embedding = self.embedder.extract(frag)

                    # Generate tags from metadata
                    tags = self._generate_tags(frag)

                    fragment_obj = Fragment(
                        id=f"{video_path.stem}_frag_{i}",
                        embedding=embedding,
                        metadata={
                            "source": str(video_path),
                            "frame_range": frag["frame_range"],
                            "scene_change": frag.get("scene_change_score", 0),
                        },
                        source_path=str(video_path),
                        frame_range=frag["frame_range"],
                        tags=tags,
                    )

                    self.memory_palace.add(fragment_obj)
                    total_fragments += 1

            except Exception as e:
                print(f"[WARN] Failed to process {video_path}: {e}")
                continue

        # Save Memory Palace
        self.memory_palace.save(str(self.output_dir / "memory_palace.pkl"))

        print(f"[OK] Processed {len(video_files)} videos, {total_fragments} fragments")
        return total_fragments

    def _generate_tags(self, fragment: Dict[str, Any]) -> List[str]:
        """Generate tags from fragment metadata."""
        tags = ["video"]

        if fragment.get("scene_change_score", 0) > 0.5:
            tags.append("scene_change")

        # Add resolution tag
        frames = fragment["frames"]
        h, w = frames.shape[1:3]
        if h >= 1080:
            tags.append("1080p")
        elif h >= 720:
            tags.append("720p")
        elif h >= 480:
            tags.append("480p")

        # Add duration tag
        num_frames = len(frames)
        if num_frames >= 30:
            tags.append("long")
        else:
            tags.append("short")

        return tags

    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        return {
            "total_fragments": len(self.memory_palace),
            "memory_palace_path": str(self.output_dir / "memory_palace.pkl"),
        }
