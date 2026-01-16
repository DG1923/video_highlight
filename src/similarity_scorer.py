"""
Similarity Scorer Module
========================
Computes frame-text similarity and performs temporal aggregation.
"""

import numpy as np
from typing import List, Optional, Literal
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ScorerConfig:
    """Configuration for similarity scorer."""
    aggregation_method: Literal["mean", "max", "top_k"] = "top_k"
    top_k: int = 3
    window_size: int = 5  # For sliding window aggregation
    smoothing_kernel_size: int = 3  # For temporal smoothing


class SimilarityScorer:
    """
    Computes and aggregates similarity scores for highlight detection.
    """
    
    def __init__(self, config: Optional[ScorerConfig] = None):
        """
        Initialize scorer.
        
        Args:
            config: ScorerConfig with scoring settings
        """
        self.config = config or ScorerConfig()
    
    def aggregate_scores(
        self,
        frame_scores: np.ndarray,
        method: Optional[str] = None,
    ) -> np.ndarray:
        """
        Aggregate scores across prompts for each frame.
        
        Args:
            frame_scores: Array of shape [num_frames, num_prompts]
            method: Aggregation method ("mean", "max", "top_k")
            
        Returns:
            Array of shape [num_frames] with aggregated scores
        """
        method = method or self.config.aggregation_method
        
        if method == "mean":
            return np.mean(frame_scores, axis=1)
        elif method == "max":
            return np.max(frame_scores, axis=1)
        elif method == "top_k":
            k = min(self.config.top_k, frame_scores.shape[1])
            # Get top-k scores for each frame and average them
            sorted_scores = np.sort(frame_scores, axis=1)[:, ::-1]
            return np.mean(sorted_scores[:, :k], axis=1)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
    
    def get_best_prompt(
        self,
        frame_scores: np.ndarray,
        prompts: List[str],
    ) -> List[str]:
        """
        Get the best matching prompt for each frame.
        
        Args:
            frame_scores: Array of shape [num_frames, num_prompts]
            prompts: List of prompt strings
            
        Returns:
            List of best matching prompts for each frame
        """
        best_indices = np.argmax(frame_scores, axis=1)
        return [prompts[i] for i in best_indices]
    
    def temporal_smoothing(
        self,
        scores: np.ndarray,
        kernel_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply temporal smoothing to avoid flickering.
        
        Uses a simple moving average with uniform kernel.
        
        Args:
            scores: Array of shape [num_frames]
            kernel_size: Size of smoothing kernel (odd number)
            
        Returns:
            Smoothed scores array
        """
        kernel_size = kernel_size or self.config.smoothing_kernel_size
        
        if kernel_size <= 1:
            return scores
        
        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        # Pad scores for edge handling
        pad_size = kernel_size // 2
        padded = np.pad(scores, pad_size, mode='edge')
        
        # Apply moving average
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(padded, kernel, mode='valid')
        
        return smoothed
    
    def sliding_window_aggregation(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        window_size: Optional[int] = None,
    ) -> List[dict]:
        """
        Aggregate scores using sliding windows.
        
        Args:
            scores: Array of shape [num_frames]
            timestamps: List of frame timestamps
            window_size: Number of frames per window
            
        Returns:
            List of dicts with window scores and time ranges
        """
        window_size = window_size or self.config.window_size
        
        if len(scores) < window_size:
            window_size = len(scores)
        
        windows = []
        
        for i in range(0, len(scores) - window_size + 1):
            window_scores = scores[i:i + window_size]
            window_timestamps = timestamps[i:i + window_size]
            
            windows.append({
                "start_time": window_timestamps[0],
                "end_time": window_timestamps[-1],
                "start_frame": i,
                "end_frame": i + window_size - 1,
                "mean_score": float(np.mean(window_scores)),
                "max_score": float(np.max(window_scores)),
                "top_k_score": float(np.mean(np.sort(window_scores)[-self.config.top_k:])),
            })
        
        return windows
    
    def find_peaks(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        min_distance: int = 5,
        threshold: float = 0.0,
    ) -> List[dict]:
        """
        Find local maxima (peaks) in scores.
        
        Args:
            scores: Array of shape [num_frames]
            timestamps: List of frame timestamps
            min_distance: Minimum frames between peaks
            threshold: Minimum score for peak
            
        Returns:
            List of peak info dicts
        """
        peaks = []
        
        for i in range(1, len(scores) - 1):
            if scores[i] < threshold:
                continue
            
            # Check if local maximum
            if scores[i] > scores[i-1] and scores[i] >= scores[i+1]:
                # Check minimum distance from last peak
                if peaks and (i - peaks[-1]["frame"]) < min_distance:
                    # Replace if this peak is higher
                    if scores[i] > peaks[-1]["score"]:
                        peaks[-1] = {
                            "frame": i,
                            "timestamp": timestamps[i],
                            "score": float(scores[i]),
                        }
                else:
                    peaks.append({
                        "frame": i,
                        "timestamp": timestamps[i],
                        "score": float(scores[i]),
                    })
        
        return peaks

    def find_peaks_scipy(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        min_distance: int = 30,
        prominence: float = 0.015,
        threshold: float = 0.12,
    ) -> List[dict]:
        """
        Find peaks using scipy for better highlight detection.
        
        This is the improved v2.0 peak detection that finds more highlights
        by using lower thresholds and prominence-based detection.
        
        Args:
            scores: Array of shape [num_frames]
            timestamps: List of frame timestamps
            min_distance: Minimum frames between peaks (~30s at 1fps)
            prominence: Minimum "prominence" of peaks (how much they stand out)
            threshold: Minimum absolute score for a peak
            
        Returns:
            List of peak info dicts with frame, timestamp, score, prominence
        """
        from scipy.signal import find_peaks as scipy_find_peaks
        
        # Find peaks with scipy
        peak_indices, properties = scipy_find_peaks(
            scores,
            distance=min_distance,
            prominence=prominence,
            height=threshold,
        )
        
        peaks = []
        for i, idx in enumerate(peak_indices):
            peaks.append({
                "frame": int(idx),
                "timestamp": float(timestamps[idx]),
                "score": float(scores[idx]),
                "prominence": float(properties["prominences"][i]),
            })
        
        # Sort by score descending
        peaks.sort(key=lambda x: x["score"], reverse=True)
        
        logger.info(f"Found {len(peaks)} peaks with scipy (threshold={threshold}, prominence={prominence})")
        
        return peaks

