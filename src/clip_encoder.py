"""
CLIP Encoder Module
===================
Wraps CLIP model for image and text encoding.
Provides efficient batch processing for video frames.
"""

import torch
import numpy as np
from PIL import Image
from typing import List, Union, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass  
class EncoderConfig:
    """Configuration for CLIP encoder."""
    model_name: str = "openai/clip-vit-large-patch14"
    device: str = "auto"  # "auto", "cuda", "cpu"
    batch_size: int = 32
    use_fp16: bool = True


class CLIPEncoder:
    """
    CLIP-based encoder for images and text.
    
    Uses HuggingFace Transformers for model loading and inference.
    """
    
    def __init__(self, config: Optional[EncoderConfig] = None):
        """
        Initialize CLIP encoder.
        
        Args:
            config: EncoderConfig with model settings
        """
        from transformers import CLIPModel, CLIPProcessor
        
        self.config = config or EncoderConfig()
        
        # Determine device
        if self.config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device
        
        logger.info(f"Loading CLIP model: {self.config.model_name}")
        logger.info(f"Using device: {self.device}")
        
        self.model = CLIPModel.from_pretrained(self.config.model_name)
        self.processor = CLIPProcessor.from_pretrained(self.config.model_name)
        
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
        logger.info(f"CLIP embedding dimension: {self.embedding_dim}")
    
    def encode_images(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Encode images to embeddings.
        
        Args:
            images: List of images (numpy arrays or PIL Images)
            normalize: Whether to L2-normalize embeddings
            
        Returns:
            Tensor of shape [N, embedding_dim]
        """
        if not images:
            return torch.empty(0, self.embedding_dim, device=self.device)
        
        # Convert numpy arrays to PIL Images
        pil_images = []
        for img in images:
            if isinstance(img, np.ndarray):
                pil_images.append(Image.fromarray(img))
            else:
                pil_images.append(img)
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(pil_images), self.config.batch_size):
            batch = pil_images[i:i + self.config.batch_size]
            
            inputs = self.processor(
                images=batch,
                return_tensors="pt",
                padding=True,
            ).to(self.device)
            
            # Convert to appropriate dtype
            if self.dtype == torch.float16:
                inputs['pixel_values'] = inputs['pixel_values'].half()
            
            with torch.no_grad():
                embeddings = self.model.get_image_features(**inputs)
            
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
            max_length=77,  # CLIP max token length
        ).to(self.device)
        
        with torch.no_grad():
            embeddings = self.model.get_text_features(**inputs)
        
        if normalize:
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        return embeddings
    
    def compute_similarity(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute cosine similarity between image and text embeddings.
        
        Args:
            image_embeddings: Tensor of shape [N, embedding_dim]
            text_embeddings: Tensor of shape [M, embedding_dim]
            
        Returns:
            Similarity matrix of shape [N, M]
        """
        # Ensure both are on same device
        image_embeddings = image_embeddings.to(self.device)
        text_embeddings = text_embeddings.to(self.device)
        
        # Cosine similarity (embeddings should already be normalized)
        similarity = image_embeddings @ text_embeddings.T
        
        return similarity
    
    def score_images(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        prompts: List[str],
    ) -> np.ndarray:
        """
        Score images against text prompts.
        
        Convenience method combining encoding and similarity.
        
        Args:
            images: List of images
            prompts: List of text prompts
            
        Returns:
            Numpy array of shape [num_images, num_prompts] with similarity scores
        """
        image_embeddings = self.encode_images(images)
        text_embeddings = self.encode_text(prompts)
        
        similarity = self.compute_similarity(image_embeddings, text_embeddings)
        
        return similarity.cpu().numpy()
