"""
Video Highlight Pipeline using CLIP
====================================
A modular pipeline for extracting highlights from videos using 
CLIP-based vision-language similarity scoring.
"""

from .pipeline import HighlightPipeline
from .video_loader import VideoLoader
from .clip_encoder import CLIPEncoder
from .similarity_scorer import SimilarityScorer
from .highlight_selector import HighlightSelector

__version__ = "0.1.0"
__all__ = [
    "HighlightPipeline",
    "VideoLoader", 
    "CLIPEncoder",
    "SimilarityScorer",
    "HighlightSelector",
]
