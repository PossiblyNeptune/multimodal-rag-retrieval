"""
Meta-Learner Model
==================
Neural network that predicts optimal modality weights given a query.

Input:  query_embedding (512) + query_type (4 one-hot)
Output: weights [w_video, w_image, w_text, w_audio] (sums to 1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConfidencePredictor(nn.Module):
    """
    Meta-learner that predicts modality weights from query features.
    
    Architecture:
        query_emb (512) + query_type (4) → 516 input
        → FC(256) → ReLU → Dropout
        → FC(128) → ReLU → Dropout
        → FC(64) → ReLU
        → FC(4) → Softmax
    """
    
    def __init__(self, query_emb_dim=512, num_modalities=4, hidden_dims=[256, 128, 64]):
        super(ConfidencePredictor, self).__init__()
        
        self.query_emb_dim = query_emb_dim
        self.num_modalities = num_modalities
        
        # Query type: [action, object, scene, audio]
        self.num_query_types = 4
        
        # Input dimension
        input_dim = query_emb_dim + self.num_query_types
        
        # Build network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        # Output layer (no dropout)
        layers.append(nn.Linear(prev_dim, num_modalities))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, query_emb, query_type_onehot):
        """
        Args:
            query_emb: (batch_size, 512) - CLIP text embeddings
            query_type_onehot: (batch_size, 4) - one-hot encoded query type
        
        Returns:
            weights: (batch_size, 4) - predicted modality weights (softmax)
        """
        # Concatenate inputs
        x = torch.cat([query_emb, query_type_onehot], dim=1)
        
        # Forward pass
        logits = self.network(x)
        
        # Softmax to get valid probability distribution
        weights = F.softmax(logits, dim=1)
        
        return weights


class WeightPredictionLoss(nn.Module):
    """
    Custom loss combining:
      1. MSE on predicted vs ground truth weights
      2. KL divergence (encourages distribution matching)
    """
    
    def __init__(self, mse_weight=0.7, kl_weight=0.3):
        super(WeightPredictionLoss, self).__init__()
        self.mse_weight = mse_weight
        self.kl_weight = kl_weight
    
    def forward(self, predicted_weights, target_weights):
        """
        Args:
            predicted_weights: (batch_size, 4)
            target_weights: (batch_size, 4)
        
        Returns:
            loss: scalar
        """
        # MSE loss
        mse_loss = F.mse_loss(predicted_weights, target_weights)
        
        # KL divergence (predicted || target)
        # Add small epsilon to avoid log(0)
        kl_loss = F.kl_div(
            torch.log(predicted_weights + 1e-8),
            target_weights,
            reduction='batchmean'
        )
        
        # Combined loss
        total_loss = self.mse_weight * mse_loss + self.kl_weight * kl_loss
        
        return total_loss, mse_loss, kl_loss


# ─── Helper Functions ─────────────────────────────────────────────────────────

def query_type_to_onehot(query_type, device='cpu'):
    """
    Convert query type string to one-hot vector.
    
    Args:
        query_type: 'action', 'object', 'scene', or 'audio'
    
    Returns:
        one_hot: (4,) tensor
    """
    type_map = {'action': 0, 'object': 1, 'scene': 2, 'audio': 3}
    idx = type_map.get(query_type, 2)  # Default to 'scene'
    
    one_hot = torch.zeros(4, device=device)
    one_hot[idx] = 1.0
    
    return one_hot


# ─── Quick Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing ConfidencePredictor...")
    
    # Create model
    model = ConfidencePredictor()
    print(f"\nModel architecture:")
    print(model)
    
    # Test forward pass
    batch_size = 8
    query_emb = torch.randn(batch_size, 512)
    query_type = torch.zeros(batch_size, 4)
    query_type[:, 0] = 1.0  # All 'action' type
    
    weights = model(query_emb, query_type)
    
    print(f"\nInput shapes:")
    print(f"  query_emb: {query_emb.shape}")
    print(f"  query_type: {query_type.shape}")
    print(f"\nOutput shape: {weights.shape}")
    print(f"Output (first sample): {weights[0].detach().numpy()}")
    print(f"Sum of weights: {weights[0].sum().item():.4f}")
    
    # Test loss
    target_weights = torch.tensor([[0.7, 0.1, 0.1, 0.1]] * batch_size)
    loss_fn = WeightPredictionLoss()
    
    total_loss, mse, kl = loss_fn(weights, target_weights)
    print(f"\nLoss values:")
    print(f"  Total: {total_loss.item():.4f}")
    print(f"  MSE: {mse.item():.4f}")
    print(f"  KL: {kl.item():.4f}")
    
    print("\n✓ Model test passed!")