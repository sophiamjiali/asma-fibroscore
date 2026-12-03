# ==============================================================================
# File    : sampler.py
# Purpose : Patient-balanced positive oversampling sampler
#
# Author  : Sophia Mengjia Li
# Created : 2026-12-02
# ==============================================================================

import numpy as np
import pandas as pd

from torch.utils.data import Sampler


# =====| Class Definition |===================================================

class PositiveWeightedSampler(Sampler):
    """
    Patient-balanced positive oversampling sampler for vessel segmentation.

    Samples each batch index with probability `pos_prob` from positives and 
    `1 - pos_prob` from negatives. Within positives, patches are weighted by
    1/n_positives_per_patient to prevent high-density patients from dominating
    training signal.

    Per-patient weighting follows established practice for imbalanced medical
    imaging datasets with inter-patient annotation variability. Negative 
    patches are weighted uniformly.
    """

    def __init__(self, 
                 manifest: pd.DataFrame, 
                 pos_prob: float = 0.5, 
                 seed    : int = 42) -> None:
        super().__init__()

        self.pos_prob = pos_prob
        self.rng      = np.random.default_rng(seed)
        self.n        = len(manifest)

        # Extract positive and negative patch indices
        manifest = manifest.reset_index(drop = True)
        pos_mask = manifest['has_vessel'].astype(bool)

        self.pos_idx = manifest.index[pos_mask].to_numpy()
        self.neg_idx = manifest.index[~pos_mask].to_numpy()

        # Per-patient inverse-frequency weights for pos. patches
        pos_manifest     = manifest.loc[pos_mask, 'sample_id']
        patient_counts   = pos_manifest.value_counts()
        patient_weights  = 1.0 / patient_counts
        patch_weights    = pos_manifest.map(patient_weights).to_numpy()
        self.pos_weights = patch_weights / patch_weights.sum()

        # Protect against RNG edge cases for training fold split
        if len(self.pos_idx) == 0:
            raise ValueError("Training fold contains no positive patches.")
        if len(self.neg_idx) == 0:
            raise ValueError("Training fold contains no negative patches.")

    
    def __iter__(self):

        # Randomly draw the ratio of positive and negative patches
        draw_positive = self.rng.random(self.n) < self.pos_prob
        n_pos = draw_positive.sum()
        n_neg = self.n - n_pos

        # Sample the patches from the dataset indices
        sampled_pos = self.rng.choice(
            self.pos_idx, 
            size    = n_pos,
            p       = self.pos_weights,
            replace = True
        )
        sampled_neg = self.rng.choice(
            self.posneg_idx_idx, 
            size    = n_neg,
            replace = True
        )

        # Shuffle the positive and negative patches for drawing
        indices = np.concatenate([sampled_pos, sampled_neg])
        self.rng.shuffle(indices)

        return iter(indices.tolist())

    
    def __len__(self) -> int:
        return self.n

# [END]