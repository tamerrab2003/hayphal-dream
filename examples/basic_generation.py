"""
Example: Basic video generation with Hyphal-Dream.
"""
from hyphal_dream import HyphalDream

# Initialize with Wan 2.1 1.3B (6GB VRAM)
dream = HyphalDream(
    model_name="wan_t2v_1.3b",
    quantization="int8",  # Reduce VRAM to ~4GB
    device="cuda",
)

# Generate video
frames = dream.generate(
    prompt="a cat playing piano, cinematic lighting",
    num_frames=81,
    height=480,
    width=480,
    output_path="cat_piano.mp4",
)

print(f"Generated {len(frames)} frames")
print(f"Status: {dream.get_status()}")
