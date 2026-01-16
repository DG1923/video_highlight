"""
Video Highlight Pipeline using CLIP
====================================
A modular pipeline for extracting highlights from videos using 
Video Highlight Pipeline
========================
Extract highlights from videos using CLIP and audio analysis.
"""

from .pipeline import HighlightPipeline, PipelineConfig, PipelineResult, extract_highlights
from .video_loader import VideoLoader
from .clip_encoder import CLIPEncoder
from .similarity_scorer import SimilarityScorer
from .highlight_selector import HighlightSelector, Highlight
from .audio_analyzer import AudioAnalyzer
from .rally_detector import RallyDetector

__all__ = [
    "HighlightPipeline",
    "PipelineConfig",
    "PipelineResult",
    "extract_highlights",
    "VideoLoader",
    "CLIPEncoder",
    "SimilarityScorer",
    "HighlightSelector",
    "Highlight",
    "AudioAnalyzer",
    "RallyDetector",
]
