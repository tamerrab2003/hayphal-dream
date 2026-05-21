"""
Test suite for Hyphal-Dream.
"""
import unittest
import numpy as np
import torch
from pathlib import Path

from hyphal_dream.types import Fragment, Gene, GeneType, DreamScript, QualityReport, QualityDimension, GenerationConfig
from hyphal_dream.model_loader.core import ModelLoader
from hyphal_dream.prompt_parser.core import PromptParser
from hyphal_dream.memory_palace.core import MemoryPalace
from hyphal_dream.hyphal_orchestrator.graph import HyphalGraph, HyphalNode, HyphalEdge
from hyphal_dream.gene_library.core import GeneLibrary
from hyphal_dream.sparse_diffuser.core import SparseDiffuser
from hyphal_dream.expert_population.core import ExpertPopulation, ExpertModel
from hyphal_dream.dream_renderer.core import DreamRenderer
from hyphal_dream.dream_critic.quality_gate import QualityGate


class TestTypes(unittest.TestCase):
    def test_fragment_creation(self):
        frag = Fragment(
            id="test",
            embedding=np.random.randn(768).astype(np.float32),
            tags=["test", "video"],
        )
        self.assertEqual(frag.id, "test")
        self.assertEqual(len(frag.tags), 2)

    def test_gene_creation(self):
        gene = Gene(
            gene_type=GeneType.TEMPORAL,
            data=np.random.randn(10, 64, 64, 3),
            fitness=0.8,
        )
        self.assertEqual(gene.gene_type, GeneType.TEMPORAL)
        self.assertEqual(gene.fitness, 0.8)


class TestPromptParser(unittest.TestCase):
    def setUp(self):
        self.parser = PromptParser()

    def test_simple_prompt(self):
        script = self.parser.parse("a cat playing piano")
        self.assertEqual(script.raw_prompt, "a cat playing piano")
        self.assertTrue(len(script.scenes) > 0)

    def test_style_extraction(self):
        script = self.parser.parse("a sunset, cinematic, slow motion")
        self.assertIn("cinematic", script.style_tags)
        self.assertIn("slow motion", script.motion_tags)

    def test_scene_decomposition(self):
        script = self.parser.parse("a cat sleeping, then a dog running")
        self.assertTrue(len(script.scenes) >= 2)


class TestMemoryPalace(unittest.TestCase):
    def setUp(self):
        self.mp = MemoryPalace(dim=768)

    def test_add_and_search(self):
        frag = Fragment(
            id="frag1",
            embedding=np.random.randn(768).astype(np.float32),
            tags=["cat", "piano"],
        )
        self.mp.add(frag)
        self.assertEqual(len(self.mp), 1)

        results = self.mp.search("cat playing piano", k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].id, "frag1")

    def test_save_load(self):
        frag = Fragment(
            id="frag1",
            embedding=np.random.randn(768).astype(np.float32),
            tags=["test"],
        )
        self.mp.add(frag)

        path = "/tmp/test_memory_palace.pkl"
        self.mp.save(path)

        mp2 = MemoryPalace(index_path=path)
        self.assertEqual(len(mp2), 1)


class TestHyphalGraph(unittest.TestCase):
    def setUp(self):
        self.graph = HyphalGraph(max_nodes=100)

    def test_add_node(self):
        node = self.graph.add_node("n1", np.random.randn(768))
        self.assertEqual(node.id, "n1")
        self.assertEqual(len(self.graph.nodes), 1)

    def test_add_edge(self):
        self.graph.add_node("n1", np.random.randn(768))
        self.graph.add_node("n2", np.random.randn(768))
        self.graph.add_edge("n1", "n2")
        self.assertEqual(len(self.graph.edges), 1)

    def test_eviction(self):
        for i in range(105):
            self.graph.add_node(f"n{i}", np.random.randn(768))
        self.assertLessEqual(len(self.graph.nodes), 100)

    def test_query(self):
        for i in range(10):
            self.graph.add_node(f"n{i}", np.random.randn(768))
        results = self.graph.query(np.random.randn(768), k=3)
        self.assertEqual(len(results), 3)


class TestGeneLibrary(unittest.TestCase):
    def setUp(self):
        self.lib = GeneLibrary()

    def test_crossover(self):
        p1 = Gene(GeneType.TEMPORAL, np.random.randn(10, 64, 64, 3), fitness=0.8)
        p2 = Gene(GeneType.TEMPORAL, np.random.randn(10, 64, 64, 3), fitness=0.7)
        child = self.lib.crossover(p1, p2)
        self.assertEqual(child.gene_type, GeneType.TEMPORAL)

    def test_mutation(self):
        gene = Gene(GeneType.SPATIAL, np.random.randn(64, 64, 3), fitness=0.8)
        mutated = self.lib.mutate(gene)
        self.assertEqual(mutated.gene_type, GeneType.SPATIAL)

    def test_evolve(self):
        pop = [Gene(GeneType.TEMPORAL, np.random.randn(10, 64, 64, 3), fitness=np.random.random())
               for _ in range(20)]
        new_pop = self.lib.evolve(pop, population_size=20)
        self.assertEqual(len(new_pop), 20)


class TestSparseDiffuser(unittest.TestCase):
    def setUp(self):
        self.diffuser = SparseDiffuser(device="cpu")

    def test_change_mask(self):
        f1 = torch.randn(1, 3, 64, 64)
        f2 = torch.randn(1, 3, 64, 64)
        mask = self.diffuser.compute_change_mask(f1, f2, use_flow=False)
        self.assertEqual(mask.shape, (1, 1, 64, 64))

    def test_dilate_mask(self):
        mask = torch.zeros(1, 1, 64, 64)
        mask[0, 0, 32, 32] = 1.0
        dilated = self.diffuser._dilate_mask(mask, kernel_size=5)
        self.assertGreater(dilated.sum().item(), 1.0)


class TestDreamRenderer(unittest.TestCase):
    def setUp(self):
        self.renderer = DreamRenderer(device="cpu")

    def test_temporal_smooth(self):
        frames = torch.randn(1, 3, 10, 64, 64)
        smoothed = self.renderer.temporal_smooth(frames, window_size=3)
        self.assertEqual(smoothed.shape, frames.shape)

    def test_color_grade(self):
        frames = torch.rand(1, 3, 64, 64)
        graded = self.renderer.color_grade(frames, style="cinematic")
        self.assertEqual(graded.shape, frames.shape)


class TestQualityGate(unittest.TestCase):
    def setUp(self):
        self.gate = QualityGate(device="cpu")

    def test_evaluate(self):
        frames = torch.rand(5, 3, 64, 64)
        report = self.gate.evaluate(frames, "test prompt")
        self.assertIsInstance(report.overall_score, float)
        self.assertGreaterEqual(report.overall_score, 0.0)
        self.assertLessEqual(report.overall_score, 1.0)

    def test_fallback(self):
        report = QualityReport(overall_score=0.3, passed=False, fallback_triggered=True)
        self.assertTrue(self.gate.should_fallback(report))


class TestModelLoader(unittest.TestCase):
    def setUp(self):
        self.loader = ModelLoader()

    def test_model_configs(self):
        self.assertIn("wan_t2v_1.3b", self.loader.MODEL_CONFIGS)
        self.assertIn("cogvideox_5b", self.loader.MODEL_CONFIGS)

    def test_get_info(self):
        info = self.loader.get_info("wan_t2v_1.3b")
        self.assertIn("min_vram_gb", info)


class TestBenchmarkSuite(unittest.TestCase):
    def setUp(self):
        self.suite = BenchmarkSuite(device="cpu")

    def test_benchmark_retrieval(self):
        mp = MemoryPalace(dim=768)
        for i in range(10):
            mp.add(Fragment(
                id=f"f{i}",
                embedding=np.random.randn(768).astype(np.float32),
                tags=["test"],
            ))

        metrics = self.suite.benchmark_retrieval(mp, ["test query 1", "test query 2"])
        self.assertIn("avg_latency_ms", metrics)


class TestIntegration(unittest.TestCase):
    """Integration tests for the full pipeline."""

    def test_pipeline_components_exist(self):
        """Verify all components can be instantiated."""
        parser = PromptParser()
        mp = MemoryPalace()
        graph = HyphalGraph()
        gene_lib = GeneLibrary()
        diffuser = SparseDiffuser(device="cpu")
        renderer = DreamRenderer(device="cpu")
        gate = QualityGate(device="cpu")
        loader = ModelLoader()

        self.assertIsNotNone(parser)
        self.assertIsNotNone(mp)
        self.assertIsNotNone(graph)
        self.assertIsNotNone(gene_lib)
        self.assertIsNotNone(diffuser)
        self.assertIsNotNone(renderer)
        self.assertIsNotNone(gate)
        self.assertIsNotNone(loader)


if __name__ == "__main__":
    unittest.main()
