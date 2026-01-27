#!/usr/bin/env python3
"""
Run demo with prompts from file.
"""
import os
import sys
from pathlib import Path

# Read prompts from file
prompts_filename = os.environ.get("PROMPTS_FILE", "football_prompts.txt")
prompts_file = Path(__file__).parent / prompts_filename
prompts = []

with open(prompts_file) as f:
    for line in f:
        line = line.strip()
        # Skip comments and empty lines
        if line and not line.startswith('#'):
            prompts.append(line)

print(f"Loaded {len(prompts)} prompts from {prompts_file.name}")

# Build command
sys.path.insert(0, str(Path(__file__).parent))

from demo import main as demo_main
import argparse

# Override sys.argv
sys.argv = [
    "demo.py",
    "--video", "https://www.youtube.com/watch?v=qTnEf8Xi13I",
    "--prompts", *prompts[:20],  # Limit to first 20 prompts
    "--fps", "1",
    "--top-k", "50",
    "--device", "cuda",
    "--use-audio",
    "--encoder", "xclip",
    "--model", "microsoft/xclip-base-patch32",
    "--clip-frames", "8",
    "--clip-stride", "4",
    "--output", str(Path(__file__).parent / "output" / "highlights_tennis.json"),
]

print(f"\nRunning with {len(sys.argv[4:-8])} prompts...")
print(f"Audio: enabled")
print(f"Output: {sys.argv[-1]}\n")

demo_main()
