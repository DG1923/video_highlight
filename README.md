# Video Highlight Pipeline

An X-CLIP/CLIP-based video highlight extraction pipeline that identifies key moments in videos using natural language queries.

## Features

- ✅ **Zero-shot highlight detection** - No training required
- ✅ **Text-guided search** - Find moments matching your text prompts
- ✅ **Video-aware scoring** - X-CLIP uses short clips instead of single frames
- ✅ **YouTube support** - Process videos directly from URLs (requires yt-dlp)
- ✅ **GPU acceleration** - Fast processing with CUDA support
- ✅ **Configurable** - Customize FPS, thresholds, and output format

## Installation

```bash
# Create virtual environment (already done with uv)
uv venv
source .venv/bin/activate
uv sync
```

## Quick Start

### Python API

```python
from src.pipeline import HighlightPipeline

# Initialize pipeline
pipeline = HighlightPipeline()

# Extract highlights
result = pipeline.process(
    video_source="/path/to/video.mp4",
    prompts=[
        "long rally in tennis",
        "winning shot",
        "exciting moment",
    ],
)

# View results
for h in result.highlights:
    print(f"[{h['start_time']:.1f}s - {h['end_time']:.1f}s] {h['matched_prompt']}")

# Save to JSON
result.to_json("highlights.json")
```

### Command Line

```bash
# Basic usage
python demo.py --video match.mp4 --prompts "long rally" "net exchange"

# With options
python demo.py \
    --video match.mp4 \
    --prompts "exciting rally" "winning shot" \
    --fps 2 \
    --top-k 5 \
    --output highlights.json

# YouTube video
python demo.py \
    --video "https://www.youtube.com/watch?v=XXXXX" \
    --prompts "goal" "celebration"
```

## How It Works

```
Video → Frame Extraction → X-CLIP Video Encoder → Clip Embeddings
                                ↓
Text Prompts → X-CLIP Text Encoder → Text Embeddings
                                ↓
              Cosine Similarity → Clip Scores
                                ↓
           Clip-to-Frame Merge → Frame Scores
                                ↓
           Temporal Aggregation → Smoothed Scores
                                ↓
            Highlight Selection → JSON Timestamps
```

1. **Extract frames** at specified FPS (default: 1 fps)
2. **Encode clips** using X-CLIP's video encoder
3. **Encode prompts** using X-CLIP's text encoder
4. **Compute similarity** between clip and text embeddings
5. **Merge clip scores** back to per-frame scores
6. **Aggregate scores** across prompts (mean/max/top-k)
7. **Apply smoothing** for temporal consistency
8. **Select highlights** using threshold, top-k, or time budget

## Configuration

```python
from src.pipeline import HighlightPipeline, PipelineConfig

config = PipelineConfig(
    # Video processing
    sample_fps=1.0,        # Frames per second to sample
    max_frames=None,       # Limit total frames (None = all)
    
    # Encoder
    encoder_type="xclip",  # "xclip" (default) or "clip"
    model_name="microsoft/xclip-base-patch32",
    device="auto",         # "auto", "cuda", "cpu"
    batch_size=32,
    use_fp16=True,         # FP16 for faster GPU inference
    clip_num_frames=8,     # Frames per clip (X-CLIP only)
    clip_stride=4,         # Slide stride in frames (X-CLIP only)
    
    # Scoring
    aggregation_method="top_k",  # "mean", "max", "top_k"
    scorer_top_k=3,
    smoothing_kernel_size=3,
    
    # Selection
    selection_method="top_k",    # "threshold", "top_k", "time_budget"
    selector_top_k=10,
    threshold=0.25,
    time_budget=300.0,     # Max highlight duration (for time_budget method)
    min_duration=2.0,      # Min highlight length
    max_duration=30.0,     # Max highlight length
    merge_gap=2.0,         # Merge nearby highlights
)

# Use classic CLIP instead of X-CLIP
# config = PipelineConfig(
#     encoder_type="clip",
#     model_name="openai/clip-vit-large-patch14",
# )

pipeline = HighlightPipeline(config)
```

## Tennis/Pickleball Prompts Examples

```python
tennis_prompts = [
    "long rally in tennis with many shots",
    "tennis player hitting a powerful winner",
    "net exchange in tennis",
    "break point in tennis match",
    "ace serve in tennis",
    "player celebrating after winning point",
]

pickleball_prompts = [
    "long pickleball rally",
    "pickleball dink exchange at the net",
    "powerful pickleball smash",
    "player making a great save",
]
```

## Output Format

```json
{
  "video_source": "/path/to/video.mp4",
  "video_metadata": {
    "duration_seconds": 3600.0,
    "fps": 30.0,
    "resolution": "1920x1080"
  },
  "prompts": ["long rally", "winning shot"],
  "highlights": [
    {
      "start_time": 45.2,
      "end_time": 52.8,
      "duration": 7.6,
      "score": 0.82,
      "matched_prompt": "long rally",
      "start_frame": 45,
      "end_frame": 52
    }
  ],
  "processing_time_seconds": 45.2,
  "total_frames_processed": 3600,
  "model_used": "openai/clip-vit-large-patch14"
}
```

## Project Structure

```
video_highlight/
├── src/
│   ├── __init__.py           # Package exports
│   ├── pipeline.py           # Main pipeline orchestration
│   ├── video_loader.py       # Video input/frame extraction
│   ├── clip_encoder.py       # CLIP model wrapper
│   ├── xclip_encoder.py      # X-CLIP model wrapper
│   ├── similarity_scorer.py  # Scoring & aggregation
│   └── highlight_selector.py # Highlight selection
├── demo.py                   # CLI demo script
├── pyproject.toml            # Project config
└── README.md
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- `librosa` (for audio analysis)
- `torch-vggish-yamnet` (for crowd detection, optional but recommended)
- CUDA (optional, for GPU acceleration)
- ~8GB disk space for CLIP model

## Audio Analysis Feature

The pipeline now supports hybrid audio analysis using **Librosa** (energy/spectral) and **PyTorch YAMNet** (event detection).

- **Librosa**: Fast, lightweight energy-based detection.
- **YAMNet**: Semantic detection of "Crowd", "Cheering", "Applause".
- **Hybrid**: Combines both for best accuracy.

Enable in config:
```python
config = PipelineConfig(
    use_audio=True,
    use_yamnet=True,  # Uses torch-vggish-yamnet (no TensorFlow!)
    audio_weight=0.3,
)
```

## License

MIT License
