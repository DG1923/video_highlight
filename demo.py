#!/usr/bin/env python3
"""
Demo script for Video Highlight Pipeline
=========================================

Usage:
    python demo.py --video path/to/video.mp4 --prompts "long rally" "winning shot"
    python demo.py --video "https://youtube.com/watch?v=..." --prompts "exciting moment"
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import HighlightPipeline, PipelineConfig


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Extract video highlights using X-CLIP/CLIP-based analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Local video with tennis prompts
  python demo.py --video match.mp4 --prompts "long tennis rally" "net exchange" "winning shot"
  
  # YouTube video  
  python demo.py --video "https://youtu.be/XXX" --prompts "exciting moment"
  
  # Custom settings
  python demo.py --video match.mp4 --prompts "rally" --fps 2 --top-k 5 --output highlights.json
        """
    )
    
    parser.add_argument(
        "--video", "-v",
        required=True,
        help="Path to video file or YouTube URL"
    )
    parser.add_argument(
        "--prompts", "-p",
        nargs="+",
        required=True,
        help="Text prompts to match (e.g., 'long rally' 'winning shot')"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Frames per second to sample (default: 1.0)"
    )
    parser.add_argument(
        "--top-k", "-k",
        type=int,
        default=10,
        help="Number of highlights to extract (default: 10)"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.12,  # v2.0: lowered from 0.25
        help="Minimum score threshold (default: 0.12)"
    )
    parser.add_argument(
        "--use-audio",
        action="store_true",
        help="Enable audio analysis for crowd cheering detection (v2.0)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path"
    )
    parser.add_argument(
        "--model",
        default="microsoft/xclip-base-patch32",
        help="Model to use (default: microsoft/xclip-base-patch32)"
    )
    parser.add_argument(
        "--encoder",
        default="xclip",
        choices=["clip", "xclip"],
        help="Encoder type to use (default: xclip)"
    )
    parser.add_argument(
        "--clip-frames",
        type=int,
        default=8,
        help="Frames per clip for X-CLIP (default: 8)"
    )
    parser.add_argument(
        "--clip-stride",
        type=int,
        default=4,
        help="Stride between clips for X-CLIP (default: 4)"
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use (default: auto)"
    )
    parser.add_argument(
        "--verbose", "-V",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    # Create config with v2.0 defaults
    config = PipelineConfig(
        sample_fps=args.fps,
        encoder_type=args.encoder,
        model_name=args.model,
        device=args.device,
        clip_num_frames=args.clip_frames,
        clip_stride=args.clip_stride,
        selection_method="peak",  # v2.0: use peak detection
        selector_top_k=args.top_k,
        threshold=args.threshold,
        use_audio=args.use_audio,  # v2.0: audio analysis
    )
    
    # Initialize pipeline
    print(f"\n🎬 Video Highlight Extractor")
    print(f"=" * 50)
    print(f"Video: {args.video}")
    print(f"Prompts: {args.prompts}")
    print(f"Settings: {args.fps} fps, top-{args.top_k}, threshold={args.threshold}")
    print(f"Model: {args.model} ({args.encoder})")
    print(f"=" * 50)
    
    try:
        pipeline = HighlightPipeline(config)
        
        # Process video
        print(f"\n⏳ Processing video...")
        result = pipeline.process(args.video, args.prompts)
        
        # Display results
        print(f"\n✅ Found {len(result.highlights)} highlights!")
        print(f"Processing time: {result.processing_time_seconds:.1f}s")
        print(f"Frames analyzed: {result.total_frames_processed}")
        
        print(f"\n📍 Highlights:")
        print("-" * 70)
        
        for i, h in enumerate(result.highlights, 1):
            print(f"{i:2d}. [{h['start_time']:6.1f}s - {h['end_time']:6.1f}s] "
                  f"Score: {h['score']:.3f} | {h['matched_prompt']}")
        
        print("-" * 70)
        
        # Save results
        if args.output:
            result.to_json(args.output)
            print(f"\n💾 Results saved to: {args.output}")
        else:
            # Print JSON to stdout
            print(f"\n📋 JSON Output:")
            print(result.to_json())
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
