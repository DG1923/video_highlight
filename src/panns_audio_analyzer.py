"""
PANNs-based Audio Analyzer Module
==================================
Semantic audio event detection using Pretrained Audio Neural Networks.

Uses PANNs trained on AudioSet (527 classes) for detecting sport-relevant
audio events like crowd cheering, applause, and whistles.
"""

import numpy as np
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class PANNsAudioAnalyzer:
    """
    Audio analyzer using PANNs for semantic event detection.
    
    Detects sport-relevant audio events such as:
    - Crowd noise
    - Cheering/applause
    - Whistles
    - Excitement indicators
    """
    
    # AudioSet class indices for sport-relevant events
    # Reference: https://github.com/audioset/ontology
    SPORT_CLASSES = {
        "Crowd": 0.0,       # Background crowd noise
        "Cheering": 0.0,    # Active cheering
        "Applause": 0.0,    # Clapping/applause
        "Whistle": 0.0,     # Referee whistle or crowd whistle
    }
    
    # AudioSet class name to index mapping (partial - key classes)
    # Full mapping available in panns_inference.labels
    AUDIOSET_CLASS_NAMES = None  # Will be populated on first use
    
    def __init__(
        self,
        device: str = "cuda",
        sample_rate: int = 32000,  # PANNs expects 32kHz
        checkpoint_path: Optional[str] = None,
    ):
        """
        Initialize PANNs audio analyzer.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
            sample_rate: Sample rate for audio (PANNs uses 32kHz)
            checkpoint_path: Path to PANNs checkpoint (None = auto-download)
        """
        self.device = device
        self.sample_rate = sample_rate
        self.checkpoint_path = checkpoint_path
        self._model = None
        self._librosa = None
        
    def _get_librosa(self):
        """Lazy import librosa."""
        if self._librosa is None:
            try:
                import librosa
                self._librosa = librosa
            except ImportError:
                raise ImportError("librosa is required. Install with: uv add librosa")
        return self._librosa
    
    def _get_model(self):
        """Lazy load PANNs model."""
        if self._model is None:
            try:
                from panns_inference import AudioTagging
                self._model = AudioTagging(
                    checkpoint_path=self.checkpoint_path,
                    device=self.device
                )
                logger.info(f"PANNs model loaded on {self.device}")
            except ImportError:
                raise ImportError(
                    "panns-inference is required. Install with: uv add panns-inference"
                )
        return self._model
    
    def _load_class_labels(self):
        """Load AudioSet class labels."""
        if self.AUDIOSET_CLASS_NAMES is None:
            try:
                from panns_inference.config import labels
                PANNsAudioAnalyzer.AUDIOSET_CLASS_NAMES = labels
                
                # Find indices for our target classes
                for class_name in self.SPORT_CLASSES.keys():
                    if class_name in labels:
                        idx = labels.index(class_name)
                        self.SPORT_CLASSES[class_name] = idx
                        logger.debug(f"AudioSet class '{class_name}' -> index {idx}")
                    else:
                        logger.warning(f"Class '{class_name}' not found in AudioSet labels")
                        
            except ImportError:
                logger.error("Could not load AudioSet labels from panns_inference")
    
    def extract_audio(
        self,
        video_path: str,
    ) -> Tuple[np.ndarray, int]:
        """
        Extract audio from video using ffmpeg.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        librosa = self._get_librosa()
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_audio = f.name
        
        try:
            # Extract audio with ffmpeg at PANNs sample rate (32kHz)
            result = subprocess.run([
                "ffmpeg", "-i", video_path,
                "-ar", str(self.sample_rate),
                "-ac", "1",  # Mono
                "-y", temp_audio
            ], capture_output=True, text=True)
            
            if result.returncode != 0:
                logger.warning(f"ffmpeg warning: {result.stderr[:200]}")
            
            # Load audio with librosa
            audio, sr = librosa.load(temp_audio, sr=self.sample_rate)
            
        finally:
            Path(temp_audio).unlink(missing_ok=True)
        
        logger.info(f"Extracted audio: {len(audio)/sr:.1f}s @ {sr}Hz (PANNs format)")
        return audio, sr
    
    def inference(
        self,
        audio: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run PANNs inference on audio.
        
        Args:
            audio: Audio array (mono, 32kHz)
            
        Returns:
            Tuple of (clipwise_output, embedding)
            - clipwise_output: (1, 527) array of class probabilities
            - embedding: (1, 2048) audio embedding
        """
        model = self._get_model()
        
        # PANNs expects (batch_size, audio_length)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        
        # Run inference
        clipwise_output, embedding = model.inference(audio)
        
        logger.debug(f"PANNs output: {clipwise_output.shape}, embedding: {embedding.shape}")
        return clipwise_output, embedding
    
    def get_sport_event_scores(
        self,
        clipwise_output: np.ndarray,
    ) -> Dict[str, float]:
        """
        Extract sport-relevant class scores from PANNs output.
        
        Args:
            clipwise_output: (1, 527) array of class probabilities
            
        Returns:
            Dict mapping class names to probabilities
        """
        self._load_class_labels()
        
        scores = {}
        for class_name, class_idx in self.SPORT_CLASSES.items():
            if class_idx >= 0:  # Valid index
                scores[class_name] = float(clipwise_output[0, int(class_idx)])
            else:
                scores[class_name] = 0.0
                
        return scores
    
    def detect_events(
        self,
        video_path: str,
        window_size: float = 10.0,  # Second analysis window
    ) -> List[Dict]:
        """
        Detect sport-relevant audio events in video.
        
        Analyzes audio in fixed-size windows and returns event probabilities.
        
        Args:
            video_path: Path to video file
            window_size: Size of analysis window in seconds
            
        Returns:
            List of dicts with timestamp and event scores
        """
        logger.info(f"Starting PANNs event detection on {video_path}")
        
        # Extract audio
        audio, sr = self.extract_audio(video_path)
        
        # Calculate window parameters
        window_samples = int(window_size * sr)
        hop_samples = window_samples // 2  # 50% overlap
        
        results = []
        num_windows = (len(audio) - window_samples) // hop_samples + 1
        
        logger.info(f"Processing {num_windows} windows of {window_size}s")
        
        for i in range(num_windows):
            start_idx = i * hop_samples
            end_idx = min(start_idx + window_samples, len(audio))
            
            # Extract window
            window_audio = audio[start_idx:end_idx]
            
            # Pad if necessary
            if len(window_audio) < window_samples:
                window_audio = np.pad(
                    window_audio,
                    (0, window_samples - len(window_audio)),
                    mode='constant'
                )
            
            # Run inference
            clipwise_output, _ = self.inference(window_audio)
            
            # Get sport event scores
            event_scores = self.get_sport_event_scores(clipwise_output)
            
            # Calculate timestamp (center of window)
            timestamp = (start_idx + end_idx) / 2 / sr
            
            results.append({
                "timestamp": float(timestamp),
                **event_scores
            })
        
        logger.info(f"Detected events for {len(results)} time windows")
        return results
    
    def get_combined_score(
        self,
        event_scores: Dict[str, float],
        weights: Optional[Dict[str, float]] = None,
    ) -> float:
        """
        Combine multiple event scores into single score.
        
        Args:
            event_scores: Dict of event scores
            weights: Optional weights for each event type
            
        Returns:
            Combined score (0-1)
        """
        if weights is None:
            # Default: equal weights for all events
            weights = {k: 1.0 for k in event_scores.keys()}
        
        total_weight = sum(weights.values())
        if total_weight == 0:
            return 0.0
        
        combined = sum(
            event_scores.get(k, 0.0) * weights.get(k, 0.0)
            for k in event_scores.keys()
        )
        
        return combined / total_weight
    
    def get_audio_scores(
        self,
        video_path: str,
        target_timestamps: List[float],
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """
        Get audio scores aligned to target timestamps.
        
        Args:
            video_path: Path to video file
            target_timestamps: List of frame timestamps to align to
            weights: Optional weights for combining event scores
            
        Returns:
            Array of audio scores aligned to target_timestamps
        """
        # Detect events
        detections = self.detect_events(video_path)
        
        if not detections:
            logger.warning("No events detected, returning zeros")
            return np.zeros(len(target_timestamps))
        
        # Extract timestamps and combined scores
        det_times = np.array([d["timestamp"] for d in detections])
        det_scores = np.array([
            self.get_combined_score(
                {k: v for k, v in d.items() if k != "timestamp"},
                weights
            )
            for d in detections
        ])
        
        # Interpolate to match target timestamps
        aligned_scores = np.interp(target_timestamps, det_times, det_scores)
        
        logger.info(
            f"Aligned PANNs scores: mean={aligned_scores.mean():.3f}, "
            f"max={aligned_scores.max():.3f}"
        )
        
        return aligned_scores
