#!/usr/bin/env python3
"""
Video Highlight Cutter
======================
Cuts and concatenates highlight segments from a video based on JSON timestamps.
"""

import json
import argparse
import logging
import tempfile
import os
from pathlib import Path
from typing import List, Dict
import sys

try:
    from moviepy.editor import VideoFileClip, concatenate_videoclips
except ImportError:
    from moviepy.video.io.VideoFileClip import VideoFileClip
    from moviepy.video.compositing.CompositeVideoClip import concatenate_videoclips

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_highlights(json_path: str) -> Dict:
    """Load highlights from JSON file."""
    with open(json_path, "r") as f:
        return json.load(f)


def cut_and_merge_highlights(
    video_path: str,
    highlights: List[Dict],
    output_path: str,
    padding: float = 0.5,  # Extra seconds before/after each highlight
    fade_duration: float = 0.3,  # Fade in/out duration
) -> str:
    """
    Cut highlight segments and merge them into a single video.

    Args:
        video_path: Path to source video
        highlights: List of highlight dicts with start_time, end_time
        output_path: Path for output video
        padding: Extra seconds to add before/after each highlight
        fade_duration: Duration of fade transitions

    Returns:
        Path to output video
    """
    logger.info(f"Loading video: {video_path}")
    video = VideoFileClip(video_path)
    video_duration = video.duration

    clips = []

    for i, h in enumerate(highlights):
        start = max(0, h["start_time"] - padding)
        end = min(video_duration, h["end_time"] + padding)

        logger.info(
            f"Cutting highlight {i + 1}: {start:.1f}s - {end:.1f}s ({h.get('matched_prompt', 'N/A')})"
        )

        clip = video.subclipped(start, end)

        # Apply fade effects if requested
        if fade_duration > 0:
            try:
                from moviepy.video.fx.fadein import fadein
                from moviepy.video.fx.fadeout import fadeout

                clip = fadein(clip, fade_duration)
                clip = fadeout(clip, fade_duration)
            except:
                # Skip fades if not available
                pass

        clips.append(clip)

    if not clips:
        logger.warning("No clips to merge!")
        video.close()
        return None

    logger.info(f"Merging {len(clips)} clips...")
    final = concatenate_videoclips(clips, method="compose")

    logger.info(f"Writing output: {output_path}")

    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Use unique temp audio file in system temp to avoid permission issues on Windows
    temp_audio = os.path.join(tempfile.gettempdir(), f"temp-audio-{os.getpid()}.m4a")

    final.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile=temp_audio,
        remove_temp=True,
        logger=None,  # Suppress moviepy output
    )

    # Cleanup
    final.close()
    video.close()
    for clip in clips:
        clip.close()

    logger.info(f"✅ Highlight video created: {output_path}")
    logger.info(f"   Duration: {final.duration:.1f}s")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Cut and merge video highlights")
    parser.add_argument("--video", "-v", required=True, help="Source video path")
    parser.add_argument(
        "--highlights", "-j", required=True, help="Highlights JSON file"
    )
    parser.add_argument("--output", "-o", required=True, help="Output video path")
    parser.add_argument(
        "--padding", type=float, default=0.5, help="Padding seconds (default: 0.5)"
    )
    parser.add_argument(
        "--fade", type=float, default=0.3, help="Fade duration (default: 0.3)"
    )

    args = parser.parse_args()

    # Load highlights
    data = load_highlights(args.highlights)
    highlights = data.get("highlights", [])

    if not highlights:
        print("❌ No highlights found in JSON file!")
        sys.exit(1)

    print(f"\n📽️  Video Highlight Cutter")
    print(f"=" * 50)
    print(f"Source: {args.video}")
    print(f"Highlights: {len(highlights)} segments")
    print(f"Output: {args.output}")
    print(f"=" * 50)

    # Process
    result = cut_and_merge_highlights(
        args.video,
        highlights,
        args.output,
        padding=args.padding,
        fade_duration=args.fade,
    )

    if result:
        print(f"\n🎬 Success! Highlight video saved to: {result}")
    else:
        print("\n❌ Failed to create highlight video")
        sys.exit(1)


if __name__ == "__main__":
    main()
