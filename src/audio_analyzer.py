"""
Audio Analyzer Module using Energy-based Detection
===================================================
Detects crowd cheering and high-energy audio moments for highlight detection.

Note: YAMNet requires TensorFlow which has heavy dependencies.
This module uses a simpler energy + spectral analysis approach with librosa.
"""

import numpy as np
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class AudioAnalyzer:
    """
    Analyzes video audio for crowd reactions and high-energy moments.

    Uses librosa for audio feature extraction instead of YAMNet
    to avoid TensorFlow dependency issues.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        use_panns: bool = False,
        panns_weight: float = 0.5,
        device: str = "cuda",
    ):
        """Initialize AudioAnalyzer with optional PANNs support.

        Args:
            sample_rate: Sample rate for librosa (16kHz)
            use_panns: Enable PANNs semantic event detection
            panns_weight: Weight for PANNs scores in hybrid mode (0-1)
            device: Device for PANNs ('cuda' or 'cpu')
        """
        self.sample_rate = sample_rate
        self.use_panns = use_panns
        self.panns_weight = panns_weight
        self.device = device
        self._librosa = None
        self._panns = None

    def _get_librosa(self):
        """Lazy import librosa."""
        if self._librosa is None:
            try:
                import librosa

                self._librosa = librosa
            except ImportError:
                raise ImportError("librosa is required. Install with: uv add librosa")
        return self._librosa

    def _get_panns(self):
        """Lazy load PANNs analyzer."""
        if self._panns is None:
            from .panns_audio_analyzer import PANNsAudioAnalyzer

            self._panns = PANNsAudioAnalyzer(device=self.device)
            logger.info(f"PANNs analyzer initialized on {self.device}")
        return self._panns

    def extract_audio(self, video_path: str) -> Tuple[np.ndarray, int]:
        """
        Extract audio from video using ffmpeg.

        Args:
            video_path: Path to video file

        Returns:
            Tuple of (audio_array, sample_rate)
        """
        librosa = self._get_librosa()

        # Create temporary file but close it immediately so ffmpeg can write to it on Windows
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_audio = f.name

        # Ensure file exists for ffmpeg
        Path(temp_audio).touch()

        try:
            # Extract audio with ffmpeg
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-i",
                    video_path,
                    "-ar",
                    str(self.sample_rate),
                    "-ac",
                    "1",  # Mono
                    "-y",
                    temp_audio,
                ],
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                logger.warning(f"ffmpeg warning: {result.stderr[:200]}")

            # Load audio with librosa
            audio, sr = librosa.load(temp_audio, sr=self.sample_rate)

        finally:
            Path(temp_audio).unlink(missing_ok=True)

        logger.info(f"Extracted audio: {len(audio) / sr:.1f}s @ {sr}Hz")
        return audio, sr

    def compute_energy_profile(
        self,
        audio: np.ndarray,
        sr: int,
        hop_length: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute RMS(Root mean square) energy profile of audio.

        Args:
            audio: Audio signal array
            sr: Sample rate
            hop_length: Hop length for frame computation

        Returns:
            Tuple of (energy_array, time_array)
        """
        librosa = self._get_librosa()

        # Compute RMS energy
        rms = librosa.feature.rms(y=audio, hop_length=hop_length)[0]

        # Convert to dB scale
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)

        # Normalize to 0-1
        rms_norm = (rms_db - rms_db.min()) / (rms_db.max() - rms_db.min() + 1e-8)

        # Compute time axis
        times = librosa.frames_to_time(
            np.arange(len(rms)), sr=sr, hop_length=hop_length
        )

        return rms_norm, times

    def compute_spectral_contrast(
        self,
        audio: np.ndarray,
        sr: int,
        hop_length: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute spectral contrast - high values indicate cheering/crowd noise.

        Args:
            audio: Audio signal array
            sr: Sample rate
            hop_length: Hop length

        Returns:
            Tuple of (contrast_score, time_array)
        """
        librosa = self._get_librosa()

        # Spectral contrast captures difference between peaks and valleys
        # High crowd noise has high spectral contrast
        contrast = librosa.feature.spectral_contrast(
            y=audio, sr=sr, hop_length=hop_length
        )

        # Average across frequency bands
        contrast_mean = np.mean(contrast, axis=0)

        # Normalize
        contrast_norm = (contrast_mean - contrast_mean.min()) / (
            contrast_mean.max() - contrast_mean.min() + 1e-8
        )

        times = librosa.frames_to_time(
            np.arange(len(contrast_mean)), sr=sr, hop_length=hop_length
        )

        return contrast_norm, times

    def detect_high_energy_moments(
        self,
        video_path: str,
        window_size: float = 2.0,
        energy_weight: float = 0.6,
        contrast_weight: float = 0.4,
    ) -> List[Dict]:
        """
        Detect high-energy audio moments that may indicate highlights.

        If use_panns=True, uses hybrid mode combining:
        - Librosa: Energy/spectral analysis (fast, general)
        - PANNs: Semantic event detection (accurate, sport-specific)

        Args:
            video_path: Path to video file
            window_size: Window size in seconds for smoothing
            energy_weight: Weight for energy feature (librosa only)
            contrast_weight: Weight for spectral contrast (librosa only)

        Returns:
            List of dicts with timestamp and audio_score
        """
        if self.use_panns:
            # Hybrid mode: librosa + PANNs
            logger.info("Using hybrid librosa + PANNs audio analysis")
            return self._detect_hybrid(video_path, window_size)
        else:
            # Librosa-only mode (original implementation)
            logger.info("Using librosa-only audio analysis")
        # Extract audio
        audio, sr = self.extract_audio(video_path)

        hop_length = 512

        # Compute features
        energy, energy_times = self.compute_energy_profile(audio, sr, hop_length)
        contrast, contrast_times = self.compute_spectral_contrast(audio, sr, hop_length)

        # Combine features
        combined = energy_weight * energy + contrast_weight * contrast

        # Apply smoothing (moving average)
        window_frames = int(window_size * sr / hop_length)
        if window_frames > 1:
            kernel = np.ones(window_frames) / window_frames
            combined = np.convolve(combined, kernel, mode="same")

        # Normalize final score
        combined = (combined - combined.min()) / (
            combined.max() - combined.min() + 1e-8
        )

        results = [
            {"timestamp": float(t), "audio_score": float(s)}
            for t, s in zip(energy_times, combined)
        ]

        logger.info(f"Computed audio scores for {len(results)} time points")
        return results

    def _detect_hybrid(
        self,
        video_path: str,
        window_size: float = 2.0,
    ) -> List[Dict]:
        """
        Hybrid detection using both librosa and PANNs.

        Args:
            video_path: Path to video file
            window_size: Window size for librosa smoothing

        Returns:
            List of dicts with timestamp and audio_score
        """
        # Get librosa scores (fast, general energy)
        audio, sr = self.extract_audio(video_path)
        hop_length = 512

        energy, energy_times = self.compute_energy_profile(audio, sr, hop_length)
        contrast, contrast_times = self.compute_spectral_contrast(audio, sr, hop_length)

        # Combine librosa features
        librosa_scores = 0.6 * energy + 0.4 * contrast

        # Apply smoothing
        window_frames = int(window_size * sr / hop_length)
        if window_frames > 1:
            kernel = np.ones(window_frames) / window_frames
            librosa_scores = np.convolve(librosa_scores, kernel, mode="same")

        # Normalize
        librosa_scores = (librosa_scores - librosa_scores.min()) / (
            librosa_scores.max() - librosa_scores.min() + 1e-8
        )

        # Get PANNs scores (semantic event detection)
        panns = self._get_panns()
        panns_events = panns.detect_events(video_path, window_size=10.0)

        # Extract PANNs timestamps and combined scores
        panns_times = np.array([e["timestamp"] for e in panns_events])
        panns_scores = np.array(
            [
                panns.get_combined_score(
                    {k: v for k, v in e.items() if k != "timestamp"}
                )
                for e in panns_events
            ]
        )

        # Interpolate PANNs scores to librosa timeline
        panns_aligned = np.interp(energy_times, panns_times, panns_scores)

        # Fuse librosa and PANNs scores
        w_librosa = 1.0 - self.panns_weight
        w_panns = self.panns_weight

        combined = w_librosa * librosa_scores + w_panns * panns_aligned

        # Normalize final scores
        combined = (combined - combined.min()) / (
            combined.max() - combined.min() + 1e-8
        )

        results = [
            {"timestamp": float(t), "audio_score": float(s)}
            for t, s in zip(energy_times, combined)
        ]

        logger.info(
            f"Hybrid audio analysis: librosa_weight={w_librosa:.1f}, "
            f"panns_weight={w_panns:.1f}, {len(results)} time points"
        )

        return results

    def get_audio_scores(
        self,
        video_path: str,
        target_timestamps: List[float],
        window_size: float = 2.0,
    ) -> np.ndarray:
        """
        Get audio scores aligned to frame timestamps.

        Args:
            video_path: Path to video file
            target_timestamps: List of frame timestamps to align to
            window_size: Smoothing window size

        Returns:
            Array of audio scores aligned to target_timestamps
        """
        detections = self.detect_high_energy_moments(video_path, window_size)

        if not detections:
            logger.warning("No audio detections, returning zeros")
            return np.zeros(len(target_timestamps))

        # Interpolate to match target timestamps
        det_times = np.array([d["timestamp"] for d in detections])
        det_scores = np.array([d["audio_score"] for d in detections])

        aligned_scores = np.interp(target_timestamps, det_times, det_scores)

        logger.info(
            f"Aligned audio scores: mean={aligned_scores.mean():.3f}, max={aligned_scores.max():.3f}"
        )

        return aligned_scores
