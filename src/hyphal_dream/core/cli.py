"""
Command-line interface for Hyphal-Dream.
"""
import argparse
import sys
from pathlib import Path

from .. import HyphalDream
from ..training.pipeline import TrainingPipeline
from ..benchmarks.suite import BenchmarkSuite


def main():
    parser = argparse.ArgumentParser(description="Hyphal-Dream: Bio-inspired video generation")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Generate
    gen_parser = subparsers.add_parser("generate", help="Generate video from prompt")
    gen_parser.add_argument("prompt", type=str, help="Text prompt")
    gen_parser.add_argument("--model", type=str, default="wan_t2v_1.3b", help="Model name")
    gen_parser.add_argument("--output", type=str, default="output.mp4", help="Output path")
    gen_parser.add_argument("--frames", type=int, default=81, help="Number of frames")
    gen_parser.add_argument("--height", type=int, default=480, help="Video height")
    gen_parser.add_argument("--width", type=int, default=480, help="Video width")
    gen_parser.add_argument("--steps", type=int, default=50, help="Inference steps")
    gen_parser.add_argument("--guidance", type=float, default=5.0, help="Guidance scale")
    gen_parser.add_argument("--seed", type=int, default=None, help="Random seed")
    gen_parser.add_argument("--quantization", type=str, default=None, choices=["int8", "int4"])
    gen_parser.add_argument("--memory-palace", type=str, default=None, help="Path to Memory Palace")

    # Download
    dl_parser = subparsers.add_parser("download", help="Download model weights")
    dl_parser.add_argument("--model", type=str, required=True, help="Model to download")

    # Train
    train_parser = subparsers.add_parser("train", help="Train Memory Palace from videos")
    train_parser.add_argument("video_dir", type=str, help="Directory with CC0 videos")
    train_parser.add_argument("--output", type=str, default="data/indexes", help="Output directory")
    train_parser.add_argument("--max-videos", type=int, default=None, help="Max videos to process")

    # Benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmark suite")
    bench_parser.add_argument("--model", type=str, default="wan_t2v_1.3b")
    bench_parser.add_argument("--output", type=str, default="report.json")
    bench_parser.add_argument("--prompts", type=str, nargs="+", default=[
        "a cat playing piano",
        "sunset over ocean waves",
        "robot dancing in neon city",
    ])

    # Serve
    serve_parser = subparsers.add_parser("serve", help="Start API server")
    serve_parser.add_argument("--host", type=str, default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)

    # Status
    subparsers.add_parser("status", help="Show system status")

    args = parser.parse_args()

    if args.command == "generate":
        dream = HyphalDream(
            model_name=args.model,
            quantization=args.quantization,
            memory_palace_path=args.memory_palace,
        )
        frames = dream.generate(
            prompt=args.prompt,
            num_frames=args.frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
            output_path=args.output,
        )
        print(f"[OK] Video saved to {args.output}")

    elif args.command == "download":
        dream = HyphalDream(model_name=args.model)
        print(f"[OK] Model {args.model} downloaded to cache")

    elif args.command == "train":
        pipeline = TrainingPipeline(
            video_dir=args.video_dir,
            output_dir=args.output,
        )
        count = pipeline.process_videos(max_videos=args.max_videos)
        print(f"[OK] Trained Memory Palace with {count} fragments")

    elif args.command == "benchmark":
        dream = HyphalDream(model_name=args.model)
        suite = BenchmarkSuite()
        from ..types import GenerationConfig
        config = GenerationConfig(model_name=args.model)
        results = suite.run_full_benchmark(dream, args.prompts, config)
        suite.save_report(args.output)
        print(f"[OK] Benchmark report saved to {args.output}")

    elif args.command == "serve":
        from .api import start_server
        start_server(host=args.host, port=args.port)

    elif args.command == "status":
        dream = HyphalDream()
        status = dream.get_status()
        for key, value in status.items():
            print(f"  {key}: {value}")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
