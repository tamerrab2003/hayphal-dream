"""
Natural Language -> DreamScript parser with scene decomposition.
"""
import re
from typing import List, Dict, Any
from ..types import DreamScript


class PromptParser:
    """
    Parse natural language prompts into structured DreamScripts.

    Supports:
    - Scene decomposition (comma-separated or explicit markers)
    - Style extraction (artistic, cinematic, etc.)
    - Motion tag extraction (camera moves, object motion)
    - Duration estimation based on complexity
    """

    STYLE_KEYWORDS = [
        "cinematic", "anime", "photorealistic", "3d render", "oil painting",
        "watercolor", "sketch", "pixel art", "stop motion", "documentary",
        "noir", "vaporwave", "cyberpunk", "steampunk", "fantasy", "sci-fi"
    ]

    MOTION_KEYWORDS = [
        "pan", "zoom", "dolly", "tracking", "orbit", "crane", "handheld",
        "slow motion", "time lapse", "fade in", "fade out", "whip pan",
        "push in", "pull out", "tilt up", "tilt down"
    ]

    def __init__(self):
        pass

    def parse(self, prompt: str) -> DreamScript:
        """
        Parse a natural language prompt into a DreamScript.

        Args:
            prompt: Raw text prompt (e.g., "a cat playing piano, cinematic, slow motion")

        Returns:
            DreamScript with scenes, styles, motion tags, duration estimate
        """
        prompt = prompt.strip().lower()

        # Extract style tags
        style_tags = [s for s in self.STYLE_KEYWORDS if s in prompt]

        # Extract motion tags
        motion_tags = [m for m in self.MOTION_KEYWORDS if m in prompt]

        # Scene decomposition by commas or explicit markers
        scenes = self._decompose_scenes(prompt)

        # Duration estimate based on complexity
        duration = self._estimate_duration(prompt, len(scenes), len(motion_tags))

        return DreamScript(
            raw_prompt=prompt,
            scenes=scenes,
            style_tags=style_tags,
            motion_tags=motion_tags,
            duration_estimate=duration
        )

    def _decompose_scenes(self, prompt: str) -> List[Dict[str, Any]]:
        """Decompose prompt into individual scene descriptions."""
        # Split by common delimiters
        parts = re.split(r'[,;]| then | and then | followed by ', prompt)
        scenes = []

        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue

            scene = {
                "index": i,
                "description": part,
                "subject": self._extract_subject(part),
                "action": self._extract_action(part),
                "environment": self._extract_environment(part),
            }
            scenes.append(scene)

        return scenes if scenes else [{"index": 0, "description": prompt, "subject": prompt, "action": "", "environment": ""}]

    def _extract_subject(self, text: str) -> str:
        """Extract the main subject from a scene description."""
        # Simple heuristic: first noun phrase
        words = text.split()
        if words:
            return words[0]
        return text

    def _extract_action(self, text: str) -> str:
        """Extract the action/verb from a scene description."""
        # Simple heuristic: look for -ing words or common verbs
        actions = re.findall(r'\b\w+ing\b', text)
        return actions[0] if actions else ""

    def _extract_environment(self, text: str) -> str:
        """Extract environment/setting from a scene description."""
        env_markers = ["in ", "on ", "at ", "under ", "over ", "near ", "inside ", "outside "]
        for marker in env_markers:
            if marker in text:
                idx = text.find(marker)
                return text[idx:].split(",")[0].strip()
        return ""

    def _estimate_duration(self, prompt: str, num_scenes: int, num_motions: int) -> float:
        """Estimate video duration based on prompt complexity."""
        base = 5.0
        base += num_scenes * 2.0  # +2s per scene
        base += num_motions * 1.5  # +1.5s per motion instruction
        return min(base, 20.0)  # Cap at 20s
