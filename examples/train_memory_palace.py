"""
Example: Train Memory Palace from CC0 videos.
"""
from hyphal_dream.training.pipeline import TrainingPipeline

# Process videos
pipeline = TrainingPipeline(
    video_dir="./videos/pexels_cc0",
    output_dir="./data/indexes",
    fragment_length=16,
)

count = pipeline.process_videos(max_videos=100)
print(f"Added {count} fragments to Memory Palace")
print(f"Stats: {pipeline.get_stats()}")
