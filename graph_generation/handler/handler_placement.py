import torch as th
import torch.nn.functional as F

def compute_placement_probs(switch_placement_pred: th.Tensor, valid_mask: th.Tensor):
    """
    Converts raw placement logits into masked probability distributions.
    
    Returns:
        probs_flat: (B, Nx*Ny) - flattened probability distribution
        probs_2d:   (B, Nx, Ny) - spatial probability distribution
    """
    B, Nx, Ny = switch_placement_pred.shape

    # Flatten spatial dimensions
    pred_flat = switch_placement_pred.reshape(B, Nx * Ny)  # (B, Nx*Ny)

    # Mask invalid positions by setting logits to -inf
    valid_flat = valid_mask.flatten()
    pred_flat[:, ~valid_flat] = float('-inf')    # invalid positions won't contribute

    # Apply softmax over flattened positions
    probs_flat = F.softmax(pred_flat, dim=1)               # softmax only sees valid positions

    # Reshape probabilities back to 2D grid
    probs_2d = probs_flat.reshape(B, Nx, Ny)               # (B, Nx, Ny)

    return probs_flat, probs_2d, pred_flat, valid_flat