"""
Video Loader Module
===================
Handles video input from local files or YouTube URLs.
Extracts frames at specified FPS for processing.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Metadata about a loaded video."""
    path: str
    fps: float
    total_frames: int
    duration_seconds: float
    width: int
    height: int


class VideoLoader:
    """
    Handles video loading and frame extraction.
    
    Supports:
    - Local video files (mp4, avi, mov, etc.)
    - YouTube URLs (requires yt-dlp)
    """
    
    def __init__(self, temp_dir: Optional[str] = None):
        """
        Initialize VideoLoader.
        
        Args:
            temp_dir: Directory for temporary files (YouTube downloads)
        """
        self.temp_dir = Path(temp_dir) if temp_dir else Path("/tmp/video_highlight")
        self.temp_dir.mkdir(parents=True, exist_ok=True)
    
    def is_youtube_url(self, source: str) -> bool:
        """Check if source is a YouTube URL."""
        youtube_patterns = [
            "youtube.com/watch",
            "youtu.be/",
            "youtube.com/shorts",
        ]
        return any(pattern in source.lower() for pattern in youtube_patterns)
    
    def download_youtube(self, url: str) -> str:
        """
        Download YouTube video using yt-dlp.
        
        Args:
            url: YouTube video URL
            
        Returns:
            Path to downloaded video file
        """
        try:
            import yt_dlp
        except ImportError:
            raise ImportError("yt-dlp is required for YouTube downloads. Install with: uv add yt-dlp")
        
        output_template = str(self.temp_dir / "%(id)s.%(ext)s")
        
        ydl_opts = {
            'format': 'best[ext=mp4]/best',
            'outtmpl': output_template,
            'quiet': True,
            'no_warnings': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info['id']
            ext = info.get('ext', 'mp4')
            return str(self.temp_dir / f"{video_id}.{ext}")
    
    def load_video(self, source: str) -> str:
        """
        Load video from source. Downloads if YouTube URL.
        
        Args:
            source: Local file path or YouTube URL
            
        Returns:
            Path to video file
        """
        if self.is_youtube_url(source):
            logger.info(f"Downloading YouTube video: {source}")
            return self.download_youtube(source)
        
        if not Path(source).exists():
            raise FileNotFoundError(f"Video file not found: {source}")
        
        return source
    
    def get_metadata(self, video_path: str) -> VideoMetadata:
        """
        Get video metadata.
        
        Args:
            video_path: Path to video file
            
        Returns:
            VideoMetadata object
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        
        cap.release()
        
        return VideoMetadata(
            path=video_path,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration,
            width=width,
            height=height,
        )
    
    def extract_frames(
        self,
        video_path: str,
        sample_fps: float = 1.0,
        max_frames: Optional[int] = None,
        start_time: float = 0.0,
        end_time: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Extract frames from video at specified sample rate.
        
        Args:
            video_path: Path to video file
            sample_fps: Frames per second to sample (default: 1 fps)
            max_frames: Maximum number of frames to extract
            start_time: Start time in seconds
            end_time: End time in seconds (None = end of video)
            
        Returns:
            Tuple of (list of frames as numpy arrays, list of timestamps)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / video_fps
        
        if end_time is None:
            end_time = duration
        
        # Calculate frame interval for sampling
        frame_interval = int(video_fps / sample_fps) if sample_fps < video_fps else 1
        
        # Calculate start and end frame indices
        start_frame = int(start_time * video_fps)
        end_frame = int(min(end_time, duration) * video_fps)
        
        frames = []
        timestamps = []
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current_frame = start_frame
        
        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Only keep frames at sample interval
            if (current_frame - start_frame) % frame_interval == 0:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
                timestamps.append(current_frame / video_fps)
                
                if max_frames and len(frames) >= max_frames:
                    break
            
            current_frame += 1
        
        cap.release()
        
        logger.info(f"Extracted {len(frames)} frames from video")
        return frames, timestamps
    
    def extract_frames_generator(
        self,
        video_path: str,
        sample_fps: float = 1.0,
        batch_size: int = 32,
    ):
        """
        Generator that yields batches of frames.
        Memory-efficient for long videos.
        
        Args:
            video_path: Path to video file
            sample_fps: Frames per second to sample
            batch_size: Number of frames per batch
            
        Yields:
            Tuple of (batch of frames, batch of timestamps)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(video_fps / sample_fps) if sample_fps < video_fps else 1
        
        frames_batch = []
        timestamps_batch = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames_batch.append(frame_rgb)
                timestamps_batch.append(frame_count / video_fps)
                
                if len(frames_batch) >= batch_size:
                    yield frames_batch, timestamps_batch
                    frames_batch = []
                    timestamps_batch = []
            
            frame_count += 1
        
        # Yield remaining frames
        if frames_batch:
            yield frames_batch, timestamps_batch
        
        cap.release()
