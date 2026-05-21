"""
Example: Benchmark the system.
"""
from hyphal_dream import HyphalDream
from hyphal_dream.benchmarks.suite import BenchmarkSuite
from hyphal_dream.types import GenerationConfig

# Initialize
dream = HyphalDream(model_name="wan_t2v_1.3b", quantization="int8")

# Run benchmarks
suite = BenchmarkSuite()
config = GenerationConfig(model_name="wan_t2v_1.3b", num_frames=81)

prompts = [
    "a cat playing piano",
    "sunset over ocean waves",
    "robot dancing in neon city",
]

results = suite.run_full_benchmark(dream, prompts, config)
suite.save_report("benchmark_report.json")

# Print summary
print("\nBenchmark Summary:")
print(f"  Speed: {results['speed']['fps']:.2f} FPS")
print(f"  VRAM: {results['vram']['peak_vram_gb']:.2f} GB")
print(f"  Quality: {results['quality']['overall_score']:.3f}")
