"""
Highlight Pipeline Module
=========================
Main orchestration class for video highlight detection.
"""

import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Optional, Union, Literal, Tuple
from dataclasses import dataclass, asdict

import numpy as np

from .video_loader import VideoLoader, VideoMetadata
from .clip_encoder import CLIPEncoder, EncoderConfig
from .xclip_encoder import XCLIPEncoder, XCLIPEncoderConfig
from .similarity_scorer import SimilarityScorer, ScorerConfig
from .highlight_selector import HighlightSelector, SelectorConfig, Highlight
from .audio_analyzer import AudioAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the highlight pipeline."""
    # Video processing
    sample_fps: float = 1.0
    max_frames: Optional[int] = None
    
    # Encoder settings
    encoder_type: Literal["clip", "xclip"] = "xclip"
    model_name: str = "microsoft/xclip-base-patch32"
    device: str = "auto"
    batch_size: int = 32
    use_fp16: bool = True
    clip_num_frames: int = 8
    clip_stride: int = 4
    
    # Scorer settings
    aggregation_method: str = "top_k"
    scorer_top_k: int = 3
    smoothing_kernel_size: int = 3
    
    # Selector settings (v2.0 defaults)
    selection_method: str = "peak"  # Changed from "top_k"
    selector_top_k: int = 10
    threshold: float = 0.12  # Lowered from 0.25
    time_budget: float = 300.0
    min_duration: float = 3.0  # Increased from 2.0
    max_duration: float = 20.0  # Reduced from 30.0
    merge_gap: float = 0.5  # Reduced from 2.0
    peak_distance: int = 30  # v2.0: frames between peaks
    peak_prominence: float = 0.015  # v2.0: peak prominence
    
    # Audio analysis (v2.0)
    use_audio: bool = False  # Enable audio analysis
    audio_weight: float = 0.3  # Audio fusion weight (0.3 = 30% audio, 70% visual)
    
    # PANNs settings (v3.0)
    use_panns: bool = False  # Enable PANNs semantic audio analysis
    panns_weight: float = 0.5  # PANNs weight in hybrid mode (0.5 = 50% PANNs, 50% librosa)
    panns_device: str = "cuda"  # Device for PANNs inference


@dataclass
class PipelineResult:
    """Result from highlight extraction."""
    video_source: str
    video_metadata: dict
    prompts: List[str]
    highlights: List[dict]
    processing_time_seconds: float
    total_frames_processed: int
    model_used: str
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        """Export result to JSON."""
        json_str = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
        
        if path:
            Path(path).write_text(json_str)
            logger.info(f"Results saved to: {path}")
        
        return json_str


class HighlightPipeline:
    """
    Main pipeline for extracting video highlights using CLIP/X-CLIP.
    
    Example:
        >>> pipeline = HighlightPipeline()
        >>> result = pipeline.process(
        ...     video_source="path/to/video.mp4",
        ...     prompts=["exciting rally", "winning shot"],
        ... )
        >>> print(result.to_json())
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the highlight pipeline.
        
        Args:
            config: PipelineConfig with all settings
        """
        self.config = config or PipelineConfig()
        
        # Initialize components
        self.video_loader = VideoLoader()
        
        if self.config.encoder_type == "xclip":
            encoder_config = XCLIPEncoderConfig(
                model_name=self.config.model_name,
                device=self.config.device,
                batch_size=self.config.batch_size,
                use_fp16=self.config.use_fp16,
            )
            self.encoder = XCLIPEncoder(encoder_config)
        else:
            encoder_config = EncoderConfig(
                model_name=self.config.model_name,
                device=self.config.device,
                batch_size=self.config.batch_size,
                use_fp16=self.config.use_fp16,
            )
            self.encoder = CLIPEncoder(encoder_config)
        
        scorer_config = ScorerConfig(
            aggregation_method=self.config.aggregation_method,
            top_k=self.config.scorer_top_k,
            smoothing_kernel_size=self.config.smoothing_kernel_size,
        )
        self.scorer = SimilarityScorer(scorer_config)
        
        selector_config = SelectorConfig(
            selection_method=self.config.selection_method,
            threshold=self.config.threshold,
            top_k=self.config.selector_top_k,
            time_budget=self.config.time_budget,
            min_duration=self.config.min_duration,
            max_duration=self.config.max_duration,
            merge_gap=self.config.merge_gap,
            peak_distance=self.config.peak_distance,
            peak_prominence=self.config.peak_prominence,
        )
        self.selector = HighlightSelector(selector_config)
        
        # Audio analyzer (v2.0/v3.0)
        if self.config.use_audio:
            self.audio_analyzer = AudioAnalyzer(
                use_panns=self.config.use_panns,
                panns_weight=self.config.panns_weight,
                device=self.config.panns_device,
            )
        else:
            self.audio_analyzer = None
        
        logger.info(
            "Highlight pipeline initialized ("
            f"encoder={self.config.encoder_type}, "
            f"audio={'hybrid PANNs+librosa' if self.config.use_panns else ('librosa' if self.config.use_audio else 'disabled')})"
        )
    
    def process(
        self,
        video_source: str,
        prompts: List[str],
        sample_fps: Optional[float] = None,
        max_frames: Optional[int] = None,
        start_time: float = 0.0,
        end_time: Optional[float] = None,
    ) -> PipelineResult:
        """
        Process video and extract highlights.
        
        Args:
            video_source: Path to video file or YouTube URL
            prompts: List of text prompts to match against
            sample_fps: Frames per second to sample (default from config)
            max_frames: Maximum frames to process
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            PipelineResult with extracted highlights
        """
        start_processing = time.time()
        
        sample_fps = sample_fps or self.config.sample_fps
        max_frames = max_frames or self.config.max_frames
        
        # Step 1: Load video
        logger.info(f"Loading video: {video_source}")
        video_path = self.video_loader.load_video(video_source)
        metadata = self.video_loader.get_metadata(video_path)
        
        logger.info(f"Video info: {metadata.duration_seconds:.1f}s, "
                   f"{metadata.fps:.1f} fps, {metadata.width}x{metadata.height}")
        
        # Step 2: Extract frames
        logger.info(f"Extracting frames at {sample_fps} fps")
        frames, timestamps = self.video_loader.extract_frames(
            video_path,
            sample_fps=sample_fps,
            max_frames=max_frames,
            start_time=start_time,
            end_time=end_time,
        )
        
        if not frames:
            raise ValueError("No frames extracted from video")
        
        logger.info(f"Extracted {len(frames)} frames")
        
        # Step 3: Encode text prompts (once)
        logger.info(f"Encoding {len(prompts)} text prompts")
        text_embeddings = self.encoder.encode_text(prompts)
        
        # Step 4: Encode frames and compute similarity
        logger.info("Encoding frames and computing similarity")
        if self.config.encoder_type == "xclip":
            clips, clip_indices = self._build_clips(frames)
            logger.info(f"Built {len(clips)} clips from {len(frames)} frames")
            clip_embeddings = self.encoder.encode_videos(clips)
            clip_similarity = self.encoder.compute_similarity(clip_embeddings, text_embeddings)
            clip_scores = clip_similarity.cpu().numpy()
            frame_scores = self._expand_clip_scores(clip_scores, clip_indices, len(frames))
        else:
            image_embeddings = self.encoder.encode_images(frames)
            frame_similarity = self.encoder.compute_similarity(image_embeddings, text_embeddings)
            frame_scores = frame_similarity.cpu().numpy()
        
        # Step 5: Aggregate scores
        logger.info("Aggregating scores")
        visual_scores = self.scorer.aggregate_scores(frame_scores)
        
        # Step 5b: Audio analysis (v2.0)
        if self.audio_analyzer:
            logger.info("Analyzing audio for crowd reactions")
            audio_scores = self.audio_analyzer.get_audio_scores(video_path, timestamps)
            
            # Fuse visual and audio scores
            w_visual = 1.0 - self.config.audio_weight
            w_audio = self.config.audio_weight
            aggregated_scores = w_visual * visual_scores + w_audio * audio_scores
            logger.info(f"Fused audio+visual (weights: {w_visual:.1f}/{w_audio:.1f})")
        else:
            aggregated_scores = visual_scores
        
        # Step 6: Apply temporal smoothing
        smoothed_scores = self.scorer.temporal_smoothing(aggregated_scores)
        
        # Step 7: Select highlights (v2.0 uses peak detection)
        logger.info("Selecting highlights")
        highlights = self.selector.select(
            smoothed_scores,
            timestamps,
            prompts,
            frame_scores,
        )
        
        processing_time = time.time() - start_processing
        
        logger.info(f"Found {len(highlights)} highlights in {processing_time:.1f}s")
        
        # Build result
        result = PipelineResult(
            video_source=video_source,
            video_metadata={
                "path": video_path,
                "duration_seconds": metadata.duration_seconds,
                "fps": metadata.fps,
                "resolution": f"{metadata.width}x{metadata.height}",
            },
            prompts=prompts,
            highlights=[h.to_dict() for h in highlights],
            processing_time_seconds=round(processing_time, 2),
            total_frames_processed=len(frames),
            model_used=self.config.model_name,
        )
        
        return result

    def _build_clips(
        self,
        frames: List[np.ndarray],
    ) -> Tuple[List[List[np.ndarray]], List[Tuple[int, int]]]:
        """
        Build sliding window clips from extracted frames.

        Returns:
            Tuple of (clips, clip_indices) where clip_indices are (start, end) frame indices.
        """
        clip_len = max(1, int(self.config.clip_num_frames))
        clip_stride = max(1, int(self.config.clip_stride))
        num_frames = len(frames)

        if num_frames == 0:
            return [], []

        if num_frames <= clip_len:
            return [frames], [(0, num_frames - 1)]

        clips: List[List[np.ndarray]] = []
        clip_indices: List[Tuple[int, int]] = []

        for start_idx in range(0, num_frames - clip_len + 1, clip_stride):
            end_idx = start_idx + clip_len - 1
            clips.append(frames[start_idx:start_idx + clip_len])
            clip_indices.append((start_idx, end_idx))

        # Ensure tail coverage
        if clip_indices:
            last_end = clip_indices[-1][1]
            if last_end < num_frames - 1:
                start_idx = max(0, num_frames - clip_len)
                end_idx = num_frames - 1
                if clip_indices[-1][0] != start_idx:
                    clips.append(frames[start_idx:start_idx + clip_len])
                    clip_indices.append((start_idx, end_idx))

        return clips, clip_indices

    def _expand_clip_scores(
        self,
        clip_scores: np.ndarray,
        clip_indices: List[Tuple[int, int]],
        num_frames: int,
    ) -> np.ndarray:
        """
        Expand clip-level scores to per-frame scores by averaging overlaps.
        """
        if num_frames == 0:
            return np.zeros((0, clip_scores.shape[1] if clip_scores.size else 0), dtype=np.float32)

        num_prompts = clip_scores.shape[1] if clip_scores.size else 0
        frame_scores = np.zeros((num_frames, num_prompts), dtype=np.float32)
        counts = np.zeros(num_frames, dtype=np.int32)

        for score, (start_idx, end_idx) in zip(clip_scores, clip_indices):
            frame_scores[start_idx:end_idx + 1] += score
            counts[start_idx:end_idx + 1] += 1

        zero_mask = counts == 0
        if np.any(zero_mask):
            logger.warning("Some frames were not covered by any clip; leaving their scores at 0.")
            counts = counts.astype(np.float32)
            counts[zero_mask] = 1.0
        else:
            counts = counts.astype(np.float32)

        frame_scores = frame_scores / counts[:, None]

        return frame_scores
    
    def process_batch(
        self,
        video_sources: List[str],
        prompts: List[str],
        output_dir: Optional[str] = None,
    ) -> List[PipelineResult]:
        """
        Process multiple videos.
        
        Args:
            video_sources: List of video paths or URLs
            prompts: Text prompts to use for all videos
            output_dir: Directory to save individual results
            
        Returns:
            List of PipelineResult objects
        """
        results = []
        
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        for i, source in enumerate(video_sources):
            logger.info(f"Processing video {i+1}/{len(video_sources)}: {source}")
            
            try:
                result = self.process(source, prompts)
                results.append(result)
                
                if output_dir:
                    output_path = Path(output_dir) / f"highlights_{i}.json"
                    result.to_json(str(output_path))
                    
            except Exception as e:
                logger.error(f"Failed to process {source}: {e}")
                continue
        
        return results


# Convenience function for quick usage
def extract_highlights(
    video_source: str,
    prompts: List[str],
    sample_fps: float = 1.0,
    top_k: int = 10,
    output_path: Optional[str] = None,
) -> dict:
    """
    Quick function to extract highlights from a video.
    
    Args:
        video_source: Path to video or YouTube URL
        prompts: List of text prompts
        sample_fps: Frames per second to sample
        top_k: Number of highlights to return
        output_path: Optional path to save JSON results
        
    Returns:
        Dictionary with highlights and metadata
    """
    config = PipelineConfig(
        sample_fps=sample_fps,
        selector_top_k=top_k,
    )
    
    pipeline = HighlightPipeline(config)
    result = pipeline.process(video_source, prompts)
    
    if output_path:
        result.to_json(output_path)
    
    return result.to_dict()
