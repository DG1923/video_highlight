"""
Highlight Selector Module
=========================
Selects and formats final highlights from scored frames.
"""

import numpy as np
from typing import List, Dict, Optional, Literal
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Highlight:
    """Represents a single highlight segment."""
    start_time: float
    end_time: float
    score: float
    matched_prompt: str
    start_frame: int
    end_frame: int
    
    def to_dict(self) -> dict:
        return {
            "start_time": round(self.start_time, 2),
            "end_time": round(self.end_time, 2),
            "duration": round(self.end_time - self.start_time, 2),
            "score": round(float(self.score), 4),
            "matched_prompt": self.matched_prompt,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
        }


@dataclass
class SelectorConfig:
    """Configuration for highlight selector."""
    selection_method: Literal["threshold", "top_k", "time_budget", "peak"] = "peak"
    threshold: float = 0.12  # Lowered from 0.25 for v2.0
    top_k: int = 10  # Number of highlights for top_k method
    time_budget: float = 300.0  # Total highlight time in seconds
    min_duration: float = 3.0  # Increased from 2.0
    max_duration: float = 20.0  # Reduced from 30.0
    merge_gap: float = 0.5  # Reduced from 2.0 for v2.0
    # Peak detection parameters (v2.0)
    peak_distance: int = 30  # Minimum frames between peaks
    peak_prominence: float = 0.015  # How much peaks stand out


class HighlightSelector:
    """
    Selects highlights from scored video frames.
    """
    
    def __init__(self, config: Optional[SelectorConfig] = None):
        """
        Initialize selector.
        
        Args:
            config: SelectorConfig with selection settings
        """
        self.config = config or SelectorConfig()
    
    def select_by_threshold(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        prompts: List[str],
        frame_scores: np.ndarray,
        threshold: Optional[float] = None,
    ) -> List[Highlight]:
        """
        Select all frames above threshold.
        
        Args:
            scores: Aggregated scores [num_frames]
            timestamps: Frame timestamps
            prompts: Text prompts
            frame_scores: Per-prompt scores [num_frames, num_prompts]
            threshold: Score threshold
            
        Returns:
            List of Highlight objects
        """
        threshold = threshold or self.config.threshold
        
        # Find frames above threshold
        above_threshold = scores >= threshold
        
        if not np.any(above_threshold):
            logger.warning(f"No frames above threshold {threshold}")
            return []
        
        # Group consecutive frames into segments
        segments = self._group_consecutive(above_threshold, timestamps, scores, frame_scores, prompts)
        
        return segments
    
    def select_top_k(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        prompts: List[str],
        frame_scores: np.ndarray,
        k: Optional[int] = None,
    ) -> List[Highlight]:
        """
        Select top-k highest scoring segments.
        
        Args:
            scores: Aggregated scores [num_frames]
            timestamps: Frame timestamps
            prompts: Text prompts
            frame_scores: Per-prompt scores [num_frames, num_prompts]
            k: Number of highlights to select
            
        Returns:
            List of Highlight objects
        """
        k = k or self.config.top_k
        
        # Get top-k frame indices
        top_indices = np.argsort(scores)[::-1][:k]
        top_indices = np.sort(top_indices)  # Sort by time
        
        # Expand to segments around peak frames
        highlights = []
        used_frames = set()
        
        for idx in top_indices:
            if idx in used_frames:
                continue
            
            # Expand segment around this frame
            start_idx, end_idx = self._expand_segment(
                idx, scores, self.config.threshold * 0.5
            )
            
            # Mark frames as used
            for i in range(start_idx, end_idx + 1):
                used_frames.add(i)
            
            # Get best prompt for this segment
            segment_scores = frame_scores[start_idx:end_idx + 1]
            avg_prompt_scores = np.mean(segment_scores, axis=0)
            best_prompt_idx = np.argmax(avg_prompt_scores)
            
            highlight = Highlight(
                start_time=timestamps[start_idx],
                end_time=timestamps[end_idx],
                score=float(np.mean(scores[start_idx:end_idx + 1])),
                matched_prompt=prompts[best_prompt_idx],
                start_frame=start_idx,
                end_frame=end_idx,
            )
            
            highlights.append(highlight)
        
        # Sort by time
        highlights.sort(key=lambda h: h.start_time)
        
        return highlights
    
    def select_by_time_budget(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        prompts: List[str],
        frame_scores: np.ndarray,
        budget: Optional[float] = None,
    ) -> List[Highlight]:
        """
        Select highlights fitting within time budget.
        
        Args:
            scores: Aggregated scores
            timestamps: Frame timestamps
            prompts: Text prompts
            frame_scores: Per-prompt scores
            budget: Total time budget in seconds
            
        Returns:
            List of Highlight objects
        """
        budget = budget or self.config.time_budget
        
        # First get candidates using top-k (generous k)
        candidates = self.select_top_k(
            scores, timestamps, prompts, frame_scores, k=len(scores) // 2
        )
        
        # Sort by score descending
        candidates.sort(key=lambda h: h.score, reverse=True)
        
        # Greedily select until budget is exhausted
        selected = []
        total_time = 0.0
        
        for candidate in candidates:
            duration = candidate.end_time - candidate.start_time
            
            if total_time + duration <= budget:
                selected.append(candidate)
                total_time += duration
        
        # Sort by time
        selected.sort(key=lambda h: h.start_time)
        
        logger.info(f"Selected {len(selected)} highlights totaling {total_time:.1f}s")
        return selected
    
    def select(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        prompts: List[str],
        frame_scores: np.ndarray,
        method: Optional[str] = None,
    ) -> List[Highlight]:
        """
        Select highlights using configured method.
        
        Args:
            scores: Aggregated scores
            timestamps: Frame timestamps
            prompts: Text prompts
            frame_scores: Per-prompt scores
            method: Selection method override
            
        Returns:
            List of Highlight objects
        """
        method = method or self.config.selection_method
        
        if method == "threshold":
            highlights = self.select_by_threshold(
                scores, timestamps, prompts, frame_scores
            )
        elif method == "top_k":
            highlights = self.select_top_k(
                scores, timestamps, prompts, frame_scores
            )
        elif method == "time_budget":
            highlights = self.select_by_time_budget(
                scores, timestamps, prompts, frame_scores
            )
        elif method == "peak":
            # v2.0: Peak detection method
            highlights = self.select_by_peaks(
                scores, timestamps, prompts, frame_scores
            )
        else:
            raise ValueError(f"Unknown selection method: {method}")
        
        # v2.0: Skip merge for peak detection (it's too aggressive)
        # Peaks are already well-separated by scipy's distance parameter
        if method != "peak":
            # Merge nearby highlights
            highlights = self.merge_nearby(highlights)
        else:
            logger.info(f"Skipping merge_nearby for peak detection (already separated)")
        
        # Filter by duration constraints
        highlights = self._filter_by_duration(highlights)
        
        return highlights
    
    def select_by_peaks(
        self,
        scores: np.ndarray,
        timestamps: List[float],
        prompts: List[str],
        frame_scores: np.ndarray,
    ) -> List[Highlight]:
        """
        Select highlights using scipy peak detection (v2.0).
        
        This is the improved method that finds multiple distinct highlights
        by detecting peaks in the score signal.
        
        Args:
            scores: Aggregated scores
            timestamps: Frame timestamps
            prompts: Text prompts
            frame_scores: Per-prompt scores
            
        Returns:
            List of Highlight objects
        """
        from scipy.signal import find_peaks as scipy_find_peaks
        
        # Find peaks with scipy
        peak_indices, properties = scipy_find_peaks(
            scores,
            distance=self.config.peak_distance,
            prominence=self.config.peak_prominence,
            height=self.config.threshold,
        )
        
        if len(peak_indices) == 0:
            logger.warning(f"No peaks found with threshold={self.config.threshold}, "
                         f"prominence={self.config.peak_prominence}")
            return []
        
        logger.info(f"Found {len(peak_indices)} peaks (scipy detection)")
        
        highlights = []
        
        # Fixed window size around peaks (seconds)
        window_before = 5.0  # 5 seconds before peak
        window_after = 5.0   # 5 seconds after peak
        
        for idx in peak_indices:
            # Use fixed window around peak instead of expand_segment
            peak_time = timestamps[idx]
            
            # Find start/end indices for fixed window
            start_time = max(0, peak_time - window_before)
            end_time = min(timestamps[-1], peak_time + window_after)
            
            # Convert back to indices
            start_idx = next((i for i, t in enumerate(timestamps) if t >= start_time), 0)
            end_idx = next((i for i, t in enumerate(timestamps) if t >= end_time), len(timestamps) - 1)
            
            # Get best prompt for this segment
            segment_scores = frame_scores[start_idx:end_idx + 1]
            avg_prompt_scores = np.mean(segment_scores, axis=0)
            best_prompt_idx = np.argmax(avg_prompt_scores)
            
            highlight = Highlight(
                start_time=timestamps[start_idx],
                end_time=timestamps[end_idx],
                score=float(scores[idx]),  # Use peak score
                matched_prompt=prompts[best_prompt_idx],
                start_frame=int(start_idx),
                end_frame=int(end_idx),
            )
            
            highlights.append(highlight)
        
        logger.info(f"Created {len(highlights)} highlights with ±{window_before:.0f}s windows")
        
        # Sort by score descending, then take top_k
        highlights.sort(key=lambda h: h.score, reverse=True)
        if len(highlights) > self.config.top_k:
            highlights = highlights[:self.config.top_k]
        
        # Sort by time for output
        highlights.sort(key=lambda h: h.start_time)
        
        return highlights
    
    def merge_nearby(
        self,
        highlights: List[Highlight],
        gap_threshold: Optional[float] = None,
    ) -> List[Highlight]:
        """
        Merge highlights that are close together.
        
        Args:
            highlights: List of highlights
            gap_threshold: Maximum gap between highlights to merge
            
        Returns:
            Merged list of highlights
        """
        if not highlights:
            return []
        
        gap_threshold = gap_threshold or self.config.merge_gap
        
        logger.info(f"Merging {len(highlights)} highlights with gap_threshold={gap_threshold}s")
        
        # Sort by start time
        sorted_highlights = sorted(highlights, key=lambda h: h.start_time)
        
        # DEBUG: Print first few highlights before merge
        if len(sorted_highlights) > 0:
            logger.debug(f"First 5 highlights before merge:")
            for i, h in enumerate(sorted_highlights[:5]):
                logger.debug(f"  {i+1}. {h.start_time:.1f}s - {h.end_time:.1f}s (score={h.score:.3f})")
        
        merged = [sorted_highlights[0]]
        merge_count = 0
        
        for current in sorted_highlights[1:]:
            last = merged[-1]
            
            # Check if should merge
            gap = current.start_time - last.end_time
            
            if gap <= gap_threshold:
                # DEBUG: Log merge action
                logger.debug(f"Merging: gap={gap:.1f}s <= {gap_threshold}s "
                           f"({last.start_time:.1f}-{last.end_time:.1f} + "
                           f"{current.start_time:.1f}-{current.end_time:.1f})")
                merge_count += 1
                
                # Merge into last highlight
                merged[-1] = Highlight(
                    start_time=last.start_time,
                    end_time=current.end_time,
                    score=(last.score + current.score) / 2,
                    matched_prompt=last.matched_prompt if last.score >= current.score else current.matched_prompt,
                    start_frame=last.start_frame,
                    end_frame=current.end_frame,
                )
            else:
                merged.append(current)
        
        logger.info(f"After merge: {len(merged)} highlights ({merge_count} merges performed)")
        
        return merged
    
    def _expand_segment(
        self,
        center_idx: int,
        scores: np.ndarray,
        min_score: float,
    ) -> tuple:
        """Expand segment around center frame while scores are above minimum."""
        start_idx = center_idx
        end_idx = center_idx
        
        # Expand backward
        while start_idx > 0 and scores[start_idx - 1] >= min_score:
            start_idx -= 1
        
        # Expand forward
        while end_idx < len(scores) - 1 and scores[end_idx + 1] >= min_score:
            end_idx += 1
        
        return start_idx, end_idx
    
    def _group_consecutive(
        self,
        mask: np.ndarray,
        timestamps: List[float],
        scores: np.ndarray,
        frame_scores: np.ndarray,
        prompts: List[str],
    ) -> List[Highlight]:
        """Group consecutive True values in mask into segments."""
        highlights = []
        
        in_segment = False
        start_idx = 0
        
        for i, val in enumerate(mask):
            if val and not in_segment:
                # Start new segment
                start_idx = i
                in_segment = True
            elif not val and in_segment:
                # End segment
                end_idx = i - 1
                highlights.append(self._create_highlight(
                    start_idx, end_idx, timestamps, scores, frame_scores, prompts
                ))
                in_segment = False
        
        # Handle segment at end
        if in_segment:
            highlights.append(self._create_highlight(
                start_idx, len(mask) - 1, timestamps, scores, frame_scores, prompts
            ))
        
        return highlights
    
    def _create_highlight(
        self,
        start_idx: int,
        end_idx: int,
        timestamps: List[float],
        scores: np.ndarray,
        frame_scores: np.ndarray,
        prompts: List[str],
    ) -> Highlight:
        """Create a Highlight object from frame range."""
        segment_scores = frame_scores[start_idx:end_idx + 1]
        avg_prompt_scores = np.mean(segment_scores, axis=0)
        best_prompt_idx = np.argmax(avg_prompt_scores)
        
        return Highlight(
            start_time=timestamps[start_idx],
            end_time=timestamps[end_idx],
            score=float(np.mean(scores[start_idx:end_idx + 1])),
            matched_prompt=prompts[best_prompt_idx],
            start_frame=start_idx,
            end_frame=end_idx,
        )
    
    def _filter_by_duration(self, highlights: List[Highlight]) -> List[Highlight]:
        """Filter highlights by duration constraints."""
        filtered = []
        
        for h in highlights:
            duration = h.end_time - h.start_time
            
            if duration < self.config.min_duration:
                logger.debug(f"Skipping highlight (too short): {duration:.1f}s")
                continue
            
            if duration > self.config.max_duration:
                # Truncate to max duration (keep center)
                excess = duration - self.config.max_duration
                h = Highlight(
                    start_time=h.start_time + excess / 2,
                    end_time=h.end_time - excess / 2,
                    score=h.score,
                    matched_prompt=h.matched_prompt,
                    start_frame=h.start_frame,
                    end_frame=h.end_frame,
                )
            
            filtered.append(h)
        
        return filtered
