#!/usr/bin/env python3
"""
Download CC0 videos from Pexels for Memory Palace training.
Requires Pexels API key (free tier: 200 requests/hour, 20,000 requests/month).
"""
import argparse
import os
import requests
from pathlib import Path
from tqdm import tqdm
import time

PEXELS_API_URL = "https://api.pexels.com/videos/search"


def download_video(url: str, output_path: str, desc: str = ""):
    """Download a single video with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))

    with open(output_path, 'wb') as f, tqdm(
        total=total_size, unit='B', unit_scale=True, desc=desc
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))


def search_pexels(query: str, api_key: str, per_page: int = 10, page: int = 1):
    """Search Pexels for CC0 videos."""
    headers = {"Authorization": api_key}
    params = {
        "query": query,
        "per_page": per_page,
        "page": page,
        "orientation": "landscape",
    }

    response = requests.get(PEXELS_API_URL, headers=headers, params=params)

    if response.status_code != 200:
        print(f"[ERROR] API error: {response.status_code} - {response.text}")
        return []

    data = response.json()
    return data.get("videos", [])


def main():
    parser = argparse.ArgumentParser(description="Download CC0 videos from Pexels")
    parser.add_argument("--api-key", type=str, required=True,
                        help="Pexels API key (get free at pexels.com/api)")
    parser.add_argument("--queries", type=str, nargs="+",
                        default=["nature", "city", "people", "animals", "technology"],
                        help="Search queries")
    parser.add_argument("--output", type=str, default="./videos",
                        help="Output directory")
    parser.add_argument("--per-query", type=int, default=10,
                        help="Videos per query")
    parser.add_argument("--max-duration", type=int, default=30,
                        help="Max video duration in seconds")
    parser.add_argument("--quality", type=str, default="sd",
                        choices=["sd", "hd"],
                        help="Video quality")

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_downloaded = 0

    for query in args.queries:
        print(f"\n[SEARCH] Query: '{query}'")

        videos = search_pexels(query, args.api_key, per_page=args.per_query)

        if not videos:
            print(f"[WARN] No videos found for '{query}'")
            continue

        for i, video in enumerate(videos):
            # Check duration
            duration = video.get("duration", 0)
            if duration > args.max_duration:
                continue

            # Get video files
            video_files = video.get("video_files", [])

            # Find appropriate quality
            selected_file = None
            for vf in video_files:
                if vf.get("quality") == args.quality:
                    selected_file = vf
                    break

            if not selected_file and video_files:
                selected_file = video_files[0]

            if not selected_file:
                continue

            # Download
            url = selected_file["link"]
            filename = f"{query}_{total_downloaded:04d}.mp4"
            output_path = output_dir / filename

            if output_path.exists():
                print(f"  [SKIP] {filename} already exists")
                total_downloaded += 1
                continue

            try:
                download_video(url, str(output_path), desc=filename)
                total_downloaded += 1

                # Rate limiting
                time.sleep(1)

            except Exception as e:
                print(f"  [ERROR] Failed to download {filename}: {e}")

    print(f"\n[OK] Downloaded {total_downloaded} videos to {output_dir}")
    print(f"[NEXT] Train Memory Palace: hyphal-dream train {output_dir} --output data/indexes")


if __name__ == "__main__":
    main()
