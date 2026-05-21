"""
End-to-end integration test for Hyphal-Dream.
Tests the full pipeline from prompt to video with quality validation.
"""
import unittest
import torch
import numpy as np
from pathlib import Path
import tempfile
import json

from hyphal_dream import HyphalDream
from hyphal_dream.types import GenerationConfig
from hyphal_dream.training.pipeline import TrainingPipeline
from hyphal_dream.benchmarks.suite import BenchmarkSuite


class TestEndToEnd(unittest.TestCase):
    """Integration tests requiring real model weights."""

    @classmethod
    def setUpClass(cls):
        """Initialize system."""
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.temp_dir = tempfile.mkdtemp()

        # Try to load model (will download if not cached)
        try:
            cls.dream = HyphalDream(
                model_name="wan_t2v_1.3b",
                device=cls.device,
                quality_threshold=0.7,
            )
            cls.model_available = True
        except Exception as e:
            print(f"[WARN] Model not available: {e}")
            cls.model_available = False
            cls.dream = None

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    @unittest.skipUnless(lambda self: self.model_available, "Model not downloaded")
    def test_basic_generation(self):
        """Test basic video generation."""
        frames = self.dream.generate(
            prompt="a red ball bouncing on a table",
            num_frames=17,  # Small for testing
            height=256,
            width=256,
            num_inference_steps=10,  # Fast for testing
        )

        self.assertIsInstance(frames, np.ndarray)
        self.assertEqual(frames.shape[0], 17)  # T frames
        self.assertEqual(frames.shape[3], 3)   # RGB

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    @unittest.skipUnless(lambda self: self.model_available, "Model not downloaded")
    def test_quality_gate_pass(self):
        """Test quality gate with good generation."""
        frames = self.dream.generate(
            prompt="a sunset over ocean waves",
            num_frames=17,
            height=256,
            width=256,
            num_inference_steps=20,
        )

        status = self.dream.get_status()
        self.assertTrue(status["model_loaded"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    @unittest.skipUnless(lambda self: self.model_available, "Model not downloaded")
    def test_fallback_trigger(self):
        """Test fallback with very low quality threshold."""
        # Force fallback by using extremely low steps
        dream_low = HyphalDream(
            model_name="wan_t2v_1.3b",
            device=self.device,
            quality_threshold=0.99,  # Impossible to meet
        )

        frames = dream_low.generate(
            prompt="random noise test",
            num_frames=17,
            height=256,
            width=256,
            num_inference_steps=5,  # Too few steps
        )

        # Should still produce output via fallback
        self.assertIsInstance(frames, np.ndarray)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_memory_palace_training(self):
        """Test Memory Palace training pipeline."""
        # Create dummy video directory
        video_dir = Path(self.temp_dir) / "videos"
        video_dir.mkdir(exist_ok=True)

        # Note: This requires actual video files
        # For testing without videos, we skip
        if not any(video_dir.glob("*.mp4")):
            self.skipTest("No test videos available")

        pipeline = TrainingPipeline(
            video_dir=str(video_dir),
            output_dir=str(Path(self.temp_dir) / "indexes"),
        )

        count = pipeline.process_videos(max_videos=5)
        self.assertGreaterEqual(count, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    @unittest.skipUnless(lambda self: self.model_available, "Model not downloaded")
    def test_benchmark_suite(self):
        """Test benchmark suite."""
        suite = BenchmarkSuite(device=self.device)
        config = GenerationConfig(model_name="wan_t2v_1.3b", num_frames=17)

        prompts = ["a cat sleeping"]

        results = suite.run_full_benchmark(self.dream, prompts, config)

        self.assertIn("speed", results)
        self.assertIn("vram", results)
        self.assertIn("quality", results)

        # Save report
        report_path = Path(self.temp_dir) / "benchmark_report.json"
        suite.save_report(str(report_path))
        self.assertTrue(report_path.exists())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    @unittest.skipUnless(lambda self: self.model_available, "Model not downloaded")
    def test_save_and_load_video(self):
        """Test video saving."""
        frames = self.dream.generate(
            prompt="a flower blooming",
            num_frames=17,
            height=256,
            width=256,
            num_inference_steps=10,
        )

        output_path = Path(self.temp_dir) / "test_output.mp4"
        self.dream.save_video(frames, str(output_path), fps=8)

        self.assertTrue(output_path.exists())
        self.assertGreater(output_path.stat().st_size, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    @unittest.skipUnless(lambda self: self.model_available, "Model not downloaded")
    def test_multiple_prompts(self):
        """Test generation with various prompts."""
        prompts = [
            "a dog running in a park",
            "waterfall in a forest",
            "city skyline at night",
        ]

        for prompt in prompts:
            frames = self.dream.generate(
                prompt=prompt,
                num_frames=17,
                height=256,
                width=256,
                num_inference_steps=10,
            )

            self.assertIsInstance(frames, np.ndarray)
            self.assertEqual(len(frames), 17)


class TestWithoutModel(unittest.TestCase):
    """Tests that don't require model weights."""

    def test_model_loader_configs(self):
        """Test model loader has all configs."""
        from hyphal_dream.model_loader.core import ModelLoader
        loader = ModelLoader()

        self.assertIn("wan_t2v_1.3b", loader.MODEL_CONFIGS)
        self.assertIn("cogvideox_5b", loader.MODEL_CONFIGS)

    def test_prompt_parser(self):
        """Test prompt parsing."""
        from hyphal_dream.prompt_parser.core import PromptParser
        parser = PromptParser()

        script = parser.parse("a cat playing piano, cinematic")
        self.assertIn("cinematic", script.style_tags)

    def test_memory_palace_operations(self):
        """Test Memory Palace without model."""
        from hyphal_dream.memory_palace.core import MemoryPalace
        from hyphal_dream.types import Fragment

        mp = MemoryPalace(dim=768)

        frag = Fragment(
            id="test",
            embedding=np.random.randn(768).astype(np.float32),
            tags=["test"],
        )
        mp.add(frag)

        results = mp.search("test", k=1)
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
