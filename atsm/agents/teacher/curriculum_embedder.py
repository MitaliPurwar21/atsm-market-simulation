"""Curriculum embedding MLP for teacher network."""
import torch
import torch.nn as nn


class CurriculumEmbedder(nn.Module):
    """Small MLP to embed config vectors into teacher observation.
    
    Takes 27-dim config vector -> outputs 64-dim embedding.
    Used as a fixed random projection: the outer loop calls it without
    gradients, so its weights are not trained.
    
    Source: PLAN Part 8, lines 477-488 (fix for Bug 3)
    """
    
    def __init__(self, input_dim: int = 27, output_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
        )
    
    def forward(self, config_vectors: torch.Tensor) -> torch.Tensor:
        """Embed config vectors.
        
        Args:
            config_vectors: Shape (batch, num_configs, 27) or (num_configs, 27)
        
        Returns:
            Mean embedding: Shape (batch, 64) or (64,)
        """
        # Embed each config
        embeddings = self.mlp(config_vectors)  # (batch?, num_configs, 64)
        
        # Average across configs
        if embeddings.dim() == 3:
            return embeddings.mean(dim=1)  # (batch, 64)
        else:
            return embeddings.mean(dim=0)  # (64,)
