"""
Rally Boundary Detection Module
================================
Detects rally start/end for accurate video cutting using audio silence
and scene change detection.
"""

import numpy as np
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class RallyDetector:
    """
    Detects rally boundaries using audio silence and scene changes.
    
    This helps cut highlights at natural boundaries (between points)
    rather than arbitrary fixed padding.
    """
    
    def __init__(
        self,
        silence_thresh: int = -40,  # dB threshold for silence
        min_silence_len: int = 1500,  # ms - minimum silence duration
        scene_threshold: float = 27.0,  # ContentDetector threshold
    ):
        self.silence_thresh = silence_thresh
        self.min_silence_len = min_silence_len
        self.scene_threshold = scene_threshold
    
    def detect_by_audio_silence(
        self,
        video_path: str,
    ) -> List[Tuple[float, float]]:
        """
        Detect rally boundaries by audio silence.
        Silence between rallies typically indicates a point was scored.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of (start_time, end_time) tuples for non-silent segments
        """
        try:
            from pydub import AudioSegment
            from pydub.silence import detect_nonsilent
        except ImportError:
            logger.warning("pydub not available, returning empty boundaries")
            return []
        
        try:
            audio = AudioSegment.from_file(video_path)
        except Exception as e:
            logger.warning(f"Failed to load audio: {e}")
            return []
        
        # Detect non-silent (active) periods
        nonsilent_ranges = detect_nonsilent(
            audio,
            min_silence_len=self.min_silence_len,
            silence_thresh=self.silence_thresh,
        )
        
        # Convert milliseconds to seconds
        boundaries = [
            (start / 1000, end / 1000)
            for start, end in nonsilent_ranges
        ]
        
        logger.info(f"Detected {len(boundaries)} non-silent segments (rallies)")
        return boundaries
    
    def detect_by_scene_change(
        self,
        video_path: str,
    ) -> List[Tuple[float, float]]:
        """
        Detect scene boundaries using visual content changes.
        
        Camera cuts often indicate replay, score display, or rally end.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of (start_time, end_time) tuples for scenes
        """
        try:
            from scenedetect import detect, ContentDetector
        except ImportError:
            logger.warning("scenedetect not available, returning empty boundaries")
            return []
        
        try:
            scene_list = detect(
                video_path,
                ContentDetector(threshold=self.scene_threshold),
            )
        except Exception as e:
            logger.warning(f"Scene detection failed: {e}")
            return []
        
        boundaries = [
            (scene[0].get_seconds(), scene[1].get_seconds())
            for scene in scene_list
        ]
        
        logger.info(f"Detected {len(boundaries)} scenes")
        return boundaries
    
    def find_rally_containing(
        self,
        highlight_time: float,
        rally_boundaries: List[Tuple[float, float]],
        padding: float = 1.0,
    ) -> Tuple[float, float]:
        """
        Find the rally segment that contains the highlight timestamp.
        
        Args:
            highlight_time: Timestamp of the highlight peak
            rally_boundaries: List of (start, end) rally boundaries
            padding: Extra padding if no exact match found
            
        Returns:
            (start_time, end_time) of the containing rally
        """
        for start, end in rally_boundaries:
            if start - padding <= highlight_time <= end + padding:
                return (start, end)
        
        # Fallback: fixed padding around highlight
        logger.debug(f"No rally found for t={highlight_time}, using fallback padding")
        return (max(0, highlight_time - 3), highlight_time + 5)
    
    def expand_to_rally_boundaries(
        self,
        start_time: float,
        end_time: float,
        rally_boundaries: List[Tuple[float, float]],
        max_expansion: float = 5.0,
    ) -> Tuple[float, float]:
        """
        Expand highlight boundaries to align with rally boundaries.
        
        Args:
            start_time: Original start time
            end_time: Original end time
            rally_boundaries: Detected rally boundaries
            max_expansion: Maximum seconds to expand
            
        Returns:
            Adjusted (start_time, end_time)
        """
        new_start = start_time
        new_end = end_time
        
        for rally_start, rally_end in rally_boundaries:
            # Expand start backward to rally start
            if rally_start <= start_time <= rally_end:
                if start_time - rally_start <= max_expansion:
                    new_start = rally_start
            
            # Expand end forward to rally end
            if rally_start <= end_time <= rally_end:
                if rally_end - end_time <= max_expansion:
                    new_end = rally_end
        
        return (new_start, new_end)


def get_smart_cut_boundaries(
    video_path: str,
    highlight_times: List[float],
    default_padding: float = 2.0,
) -> List[Tuple[float, float]]:
    """
    Convenience function to get smart cut boundaries for highlights.
    
    Args:
        video_path: Path to video
        highlight_times: List of highlight center timestamps
        default_padding: Fallback padding if no rally detected
        
    Returns:
        List of (start, end) tuples aligned to rally boundaries
    """
    detector = RallyDetector()
    
    # Try audio-based detection first
    boundaries = detector.detect_by_audio_silence(video_path)
    
    if not boundaries:
        # Fallback to scene-based
        boundaries = detector.detect_by_scene_change(video_path)
    
    if not boundaries:
        # Final fallback: fixed padding
        logger.warning("No rally boundaries detected, using fixed padding")
        return [
            (max(0, t - default_padding), t + default_padding + 3)
            for t in highlight_times
        ]
    
    # Find rally for each highlight
    results = []
    for t in highlight_times:
        start, end = detector.find_rally_containing(t, boundaries)
        results.append((start, end))
    
    return results
