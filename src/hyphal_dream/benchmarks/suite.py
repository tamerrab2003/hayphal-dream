"""
Benchmark Suite: Speed, VRAM, quality, retrieval, end-to-end validation.
"""
import time
import torch
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import asdict
import json
from pathlib import Path

from ..types import GenerationConfig, QualityReport
from ..dream_critic.quality_gate import QualityGate


class BenchmarkSuite:
    """
    Comprehensive benchmark suite for Hyphal-Dream.

    Metrics:
    - Speed: FPS, time per frame, total generation time
    - VRAM: Peak memory, average memory, memory efficiency
    - Quality: All 6 dimensions from QualityGate
    - Retrieval: Fragment match accuracy, search latency
    - End-to-end: Full pipeline from prompt to video
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.results: Dict[str, Any] = {}

    def benchmark_speed(self, pipeline_fn, config: GenerationConfig,
                        num_runs: int = 3) -> Dict[str, float]:
        """
        Benchmark generation speed.

        Args:
            pipeline_fn: Function that takes config and returns frames
            config: Generation configuration
            num_runs: Number of runs for averaging

        Returns:
            Speed metrics dict
        """
        times = []
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.time()

            frames = pipeline_fn(config)

            torch.cuda.synchronize()
            elapsed = time.time() - start
            times.append(elapsed)

        num_frames = config.num_frames
        avg_time = np.mean(times)

        metrics = {
            "total_time_sec": float(avg_time),
            "time_per_frame_ms": float(avg_time / num_frames * 1000),
            "fps": float(num_frames / avg_time),
            "std_time_sec": float(np.std(times)),
            "num_frames": num_frames,
        }

        self.results["speed"] = metrics
        return metrics

    def benchmark_vram(self, pipeline_fn, config: GenerationConfig) -> Dict[str, float]:
        """
        Benchmark VRAM usage during generation.
        """
        if not torch.cuda.is_available():
            return {"error": "CUDA not available"}

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        initial_memory = torch.cuda.memory_allocated() / 1e9

        frames = pipeline_fn(config)

        peak_memory = torch.cuda.max_memory_allocated() / 1e9
        final_memory = torch.cuda.memory_allocated() / 1e9

        metrics = {
            "peak_vram_gb": float(peak_memory),
            "initial_vram_gb": float(initial_memory),
            "final_vram_gb": float(final_memory),
            "generation_vram_gb": float(peak_memory - initial_memory),
        }

        self.results["vram"] = metrics
        return metrics

    def benchmark_quality(self, frames: torch.Tensor, prompt: str,
                          prev_frames: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        Benchmark output quality.
        """
        gate = QualityGate(device=self.device)
        report = gate.evaluate(frames, prompt, prev_frames)

        metrics = {
            "overall_score": report.overall_score,
            "passed": report.passed,
            "fallback_triggered": report.fallback_triggered,
            **report.dimensions,
        }

        self.results["quality"] = metrics
        return metrics

    def benchmark_retrieval(self, memory_palace, queries: List[str],
                            k: int = 10) -> Dict[str, float]:
        """
        Benchmark Memory Palace retrieval performance.
        """
        import time

        latencies = []
        for query in queries:
            start = time.time()
            results = memory_palace.search(query, k=k)
            elapsed = time.time() - start
            latencies.append(elapsed)

        metrics = {
            "avg_latency_ms": float(np.mean(latencies) * 1000),
            "p99_latency_ms": float(np.percentile(latencies, 99) * 1000),
            "queries_per_sec": float(len(queries) / sum(latencies)),
            "num_queries": len(queries),
        }

        self.results["retrieval"] = metrics
        return metrics

    def run_full_benchmark(self, dream_system, prompts: List[str],
                           config: GenerationConfig) -> Dict[str, Any]:
        """
        Run complete benchmark suite.

        Args:
            dream_system: HyphalDream instance
            prompts: List of test prompts
            config: Generation configuration

        Returns:
            Complete benchmark results
        """
        print("[BENCH] Starting full benchmark suite...")

        # Speed benchmark
        def pipeline_fn(cfg):
            return dream_system.generate(prompts[0], num_frames=cfg.num_frames)

        print("[BENCH] Benchmarking speed...")
        self.benchmark_speed(pipeline_fn, config)

        # VRAM benchmark
        print("[BENCH] Benchmarking VRAM...")
        self.benchmark_vram(pipeline_fn, config)

        # Quality benchmark on first prompt
        print("[BENCH] Benchmarking quality...")
        frames = dream_system.generate(prompts[0], num_frames=config.num_frames)
        self.benchmark_quality(frames, prompts[0])

        # Retrieval benchmark
        if hasattr(dream_system, "memory_palace") and dream_system.memory_palace:
            print("[BENCH] Benchmarking retrieval...")
            self.benchmark_retrieval(dream_system.memory_palace, prompts)

        # Summary
        self.results["summary"] = {
            "model": config.model_name,
            "quantization": config.quantization,
            "num_frames": config.num_frames,
            "device": self.device,
        }

        print("[BENCH] Benchmark complete.")
        return self.results

    def save_report(self, path: str):
        """Save benchmark report to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"[OK] Benchmark report saved to {path}")

    def compare_to_baseline(self, baseline_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare current results to baseline."""
        comparison = {}

        for metric in ["speed", "vram", "quality"]:
            if metric in self.results and metric in baseline_results:
                current = self.results[metric]
                baseline = baseline_results[metric]

                comparison[metric] = {}
                for key in current:
                    if key in baseline and isinstance(current[key], (int, float)):
                        diff = current[key] - baseline[key]
                        pct = (diff / baseline[key] * 100) if baseline[key] != 0 else 0
                        comparison[metric][key] = {
                            "current": current[key],
                            "baseline": baseline[key],
                            "diff": diff,
                            "pct_change": pct,
                        }

        return comparison
