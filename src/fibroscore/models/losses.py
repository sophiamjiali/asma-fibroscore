# ==============================================================================
# File    : losses.py
# Purpose : Loss function definitions
#
# Notes   : Flocal Tversky Loss (FTL) + Dice on tissue pixels
#
# Author  : Sophia Mengjia Li
# Created : 2026-12-07
# ==============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from surface_distance import (
    compute_surface_dice_at_tolerance, 
    compute_surface_distances
)

# =====| Tversky Loss |=========================================================

class FocalTverskyLoss(nn.Module):
    """
    Region-based loss function for semantic semgnetation. Combines assymetric 
    overlap weighting of the Tversky index with a focal exponent to mitigate 
    severe class imbalance and small target regions.
    """

    def __init__(self,
                 alpha: float = 0.3,
                 beta : float = 0.7,
                 gamma: float = 0.75,
                 smoot: float = 1.0):
        super().__init__()
        self.alpha  = alpha
        self.beta   = beta
        self.gamma  = gamma
        self.smooth = smooth


    def forward(self, 
                logits: torch.Tensor,
                targets: torch.Tensor,
                tissue: torch.Tensor) -> torch.Tensor:
        
        # Restrict all terms to tissue pixels only
        probs   = torch.sigmoid(logits)
        probs   = (probs * tissue).view(-1)
        targets = (targets * tissue).view(-1)

        # Compute true positives, false positives, false negatives
        TP = (probs * targets).sum()
        FP = (probs * (1 - targets)).sum()
        FN = ((1 - probs) * targets).sum()
 
        # Compute the Tversky Index using each rate and parameter
        tversky_index = ((TP + self.smooth) / 
                         (TP + self.alpha * FP + self.beta * FN + self.smooth))
 
        return (1 - tversky_index) ** self.gamma

    
# =====| Boundary Loss |========================================================

def boundary_loss(pred_probs: torch.Tensor,
                  dist_map  : torch.Tensor,
                  fg_mask   : torch.Tensor,
                  eps       : float = 1e-6) -> torch.Tensor: 
    """
    Penalizes prediction mass weighted by the distance from the ground-truth 
    (GT) boundary. Normalzied by foreground pixel count to prevent background 
    pixel volume from dominating the gradient signal.
    """

    per_pixel = pred_probs * dist_map
    return per_pixel.sum() / (fg_mask.sum() + eps)


# =====| Dice Loss |============================================================

class MaskedDiceLoss(nn.Module):
    """
    Soft Dice loss restricted to tissue pixels. Complements FTL by optimizing 
    global region overlap.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    
    def forward(self,
                logits : torch.Tensor,
                targets: torch.Tensor,
                tissue : torch.Tensor) -> torch.Tensor:

        # Restrict all terms to tissue pixels only
        probs   = torch.sigmoid(logits)
        probs   = (probs * tissue).view(-1)
        targets = (targets * tissue).view(-1)
 
        # Compute the intersection as the loss value
        intersection = (probs * targets).sum()
        return (1 - (2 * intersection) / 
                (probs.sum() + targets.sum() + self.smooth))


def dice_score(pred, true, eps = 1e-8):
    """Per-sample Dice; smooth in denominator only."""
 
    dims             = tuple(range(1, pred.ndim))
    intersection     = (pred * true).sum(dim = dims)
    denom            = pred.sum(dim = dims) + true.sum(dim = dims)
    dice             = (2 * intersection) / (denom + eps)
    dice[denom == 0] = float("nan")
    return dice
 
 
def per_sample_dice(preds, target, num_classes = 2, include_background = False, 
                    eps = 1e-6) -> torch.Tensor:
    """
    Per-sample foreground Dice score; excludes samples with no
    positive pixels in either prediction or target.
    """
 
    preds_oh  = F.one_hot(preds, num_classes).permute(0, 3, 1, 2).bool()
    target_oh = F.one_hot(target, num_classes).permute(0, 3, 1, 2).bool()
 
    if not include_background:
        preds_oh, target_oh = preds_oh[:, 1:], target_oh[:, 1:]
 
    dims = tuple(range(2, preds_oh.ndim))
 
    intersection = (preds_oh & target_oh).sum(dim=dims + (1,)).float()
    union        = (preds_oh.sum(dim = dims + (1,)).float() + 
                    target_oh.sum(dim = dims + (1,)).float())
 
    # Exclude true-negative samples from aggregation
    dice = (2 * intersection + eps) / (union + eps)
    dice[union == 0] = float("nan")
 
    return dice
 
 
def per_sample_surface_dice(y_pred, y, tolerance, spacing_mm = (1.0, 1.0)):
    """One-shot NSD for a bathc of one-hot predictions/targets."""
    out = []
    for b in range(y_pred.shape[0]):
        sd = compute_surface_distances(
            y[b, 1].cpu().numpy().astype(bool), 
            y_pred[b, 1].cpu().numpy().astype(bool), 
            spacing_mm
        )
        out.append(compute_surface_dice_at_tolerance(sd, tolerance))

    return torch.tensor(out)
 
 
def best_dice_threshold(probs     : torch.Tensor,
                        targets   : torch.Tensor,
                        thresholds: torch.Tensor | None = None
                       ) -> tuple[float, float]:
    """
    Sweep thresholds, return (best_threshold, best_dice) over full accumulated
    val set.
    """

    if thresholds is None: thresholds = torch.linspace(0.1, 0.9, 17)
 
    best_t, best_d = 0.5, -1.0
    for t in thresholds: 
        pred  = (probs > t).float()
        inter = (pred * targets).sum()
        dice  = (2 * inter / (pred.sum() + targets.sum() + 1e-6)).item()

        if dice > best_d: best_t, best_d = t.item(), dice
        
    return best_t, best_d

# [END]