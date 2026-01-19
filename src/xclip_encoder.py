"""
X-CLIP Encoder Module
=====================
Wraps X-CLIP model for video and text encoding.
Provides efficient batch processing for short video clips.
"""

import torch
import numpy as np
from PIL import Image
from typing import List, Union, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class XCLIPEncoderConfig:
    """Configuration for X-CLIP encoder."""
    model_name: str = "microsoft/xclip-base-patch32"
    device: str = "auto"  # "auto", "cuda", "cpu"
    batch_size: int = 8
    use_fp16: bool = True


class XCLIPEncoder:
    """
    X-CLIP-based encoder for videos and text.

    Uses HuggingFace Transformers for model loading and inference.
    """

    def __init__(self, config: Optional[XCLIPEncoderConfig] = None):
        """
        Initialize X-CLIP encoder.

        Args:
            config: XCLIPEncoderConfig with model settings
        """
        from transformers import XCLIPModel, XCLIPProcessor

        self.config = config or XCLIPEncoderConfig()

        # Determine device
        if self.config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device

        logger.info(f"Loading X-CLIP model: {self.config.model_name}")
        logger.info(f"Using device: {self.device}")

        self.model = XCLIPModel.from_pretrained(self.config.model_name)
        self.processor = XCLIPProcessor.from_pretrained(self.config.model_name)

        # Ensure model and all sub-models return dict outputs (fix for pooler_output error)
        self.model.config.return_dict = True
        if hasattr(self.model, 'vision_model') and hasattr(self.model.vision_model, 'config'):
            self.model.vision_model.config.return_dict = True
        if hasattr(self.model, 'mit') and hasattr(self.model.mit, 'config'):
            self.model.mit.config.return_dict = True
        
        self.model.to(self.device)
        self.model.eval()

        # Use FP16 for faster inference on GPU
        if self.config.use_fp16 and self.device == "cuda":
            self.model = self.model.half()
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32

        # Get embedding dimension
        self.embedding_dim = self.model.config.projection_dim
        logger.info(f"X-CLIP embedding dimension: {self.embedding_dim}")

    def _to_pil(self, frame: Union[np.ndarray, Image.Image]) -> Image.Image:
        if isinstance(frame, np.ndarray):
            return Image.fromarray(frame)
        return frame

    def encode_videos(
        self,
        videos: List[List[Union[np.ndarray, Image.Image]]],
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Encode video clips to embeddings.

        Args:
            videos: List of clips, each clip is a list of frames
            normalize: Whether to L2-normalize embeddings

        Returns:
            Tensor of shape [N, embedding_dim]
        """
        if not videos:
            return torch.empty(0, self.embedding_dim, device=self.device)

        pil_videos: List[List[Image.Image]] = []
        for clip in videos:
            pil_videos.append([self._to_pil(frame) for frame in clip])

        all_embeddings = []

        # Process in batches
        for i in range(0, len(pil_videos), self.config.batch_size):
            batch = pil_videos[i:i + self.config.batch_size]

            inputs = self.processor(
                videos=batch,
                return_tensors="pt",
            )

            pixel_values = inputs.get("pixel_values") if inputs else None
            if pixel_values is None:
                # Some transformer versions ignore `videos` in XCLIPProcessor
                inputs = self.processor.image_processor(
                    batch,
                    return_tensors="pt",
                )
                pixel_values = inputs.get("pixel_values") if inputs else None

            if pixel_values is None:
                raise ValueError(
                    "XCLIPProcessor did not return pixel_values for video input. "
                    f"Available keys: {list(inputs.keys()) if inputs else []}"
                )

            pixel_values = pixel_values.to(self.device)

            # Convert to appropriate dtype
            if self.dtype == torch.float16:
                pixel_values = pixel_values.half()

            with torch.no_grad():
                # Custom implementation to fix pooler_output issue
                # Replaces: embeddings = self.model.get_video_features(pixel_values=pixel_values)
                batch_size, num_frames, num_channels, height, width = pixel_values.shape
                pixel_values_reshaped = pixel_values.reshape(-1, num_channels, height, width)
                
                # Call vision model with return_dict=True
                vision_outputs = self.model.vision_model(
                    pixel_values=pixel_values_reshaped,
                    return_dict=True
                )
                video_embeds = vision_outputs.pooler_output
                video_embeds = self.model.visual_projection(video_embeds)
                cls_features = video_embeds.view(batch_size, num_frames, -1)
                
                # Call MIT (multiframe integration transformer) with return_dict=True  
                mit_outputs = self.model.mit(cls_features, return_dict=True)
                embeddings = mit_outputs.pooler_output

            if normalize:
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

            all_embeddings.append(embeddings)

        return torch.cat(all_embeddings, dim=0)

    def encode_text(
        self,
        texts: List[str],
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Encode text prompts to embeddings.

        Args:
            texts: List of text strings
            normalize: Whether to L2-normalize embeddings

        Returns:
            Tensor of shape [N, embedding_dim]
        """
        if not texts:
            return torch.empty(0, self.embedding_dim, device=self.device)

        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,  # CLIP-style token limit
        ).to(self.device)

        with torch.no_grad():
            embeddings = self.model.get_text_features(**inputs)

        if normalize:
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        return embeddings

    def compute_similarity(
        self,
        video_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute cosine similarity between video and text embeddings.

        Args:
            video_embeddings: Tensor of shape [N, embedding_dim]
            text_embeddings: Tensor of shape [M, embedding_dim]

        Returns:
            Similarity matrix of shape [N, M]
        """
        # Ensure both are on same device
        video_embeddings = video_embeddings.to(self.device)
        text_embeddings = text_embeddings.to(self.device)

        # Cosine similarity (embeddings should already be normalized)
        similarity = video_embeddings @ text_embeddings.T

        return similarity

    def score_clips(
        self,
        videos: List[List[Union[np.ndarray, Image.Image]]],
        prompts: List[str],
    ) -> np.ndarray:
        """
        Score video clips against text prompts.

        Convenience method combining encoding and similarity.

        Args:
            videos: List of video clips (each clip is list of frames)
            prompts: List of text prompts

        Returns:
            Numpy array of shape [num_clips, num_prompts] with similarity scores
        """
        video_embeddings = self.encode_videos(videos)
        text_embeddings = self.encode_text(prompts)

        similarity = self.compute_similarity(video_embeddings, text_embeddings)

        return similarity.cpu().numpy()
