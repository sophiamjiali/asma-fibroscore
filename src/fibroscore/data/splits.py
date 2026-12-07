# ==============================================================================
# File    : splits.py
# Purpose : Patient-level stratified k-fold assignment and CHIP label attach.
#
# Author  : Sophia Mengjia Li
# Created : 2026-12-07
# ==============================================================================

from __future__ import annotations

import logging

import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

logger = logger.getLogger(__name__)


def assign_chip_labels(manifest      : pd.DataFrame,
                       labels        : pd.DataFrame,
                       positive_label: str,
                       negative_label: str) -> pd.DataFrame: 
    """Attach boolean `chip_status` to every patch."""

    # Extract sample IDs from the provided labels; different format vs manifest
    ids = labels['SampleID'].astype(str)
    chip_map: dict[str, bool] = {}

    for sample_id, manifest['sample_id'].unique():
        hit = (labels[ids.str.lower()
                .map(lambda s, sid = sample_id: s in sid.lower())])

        # Each sample ID must map to only one CHIP label
        if len(hit) != 1:
            raise ValueError(
                f"sample_id '{sample_id}' matches {len(hit)} CHIP labels "
                f"({hit['SampleID'].tolist()}); expected exactly 1"
            )
        value = hit.iloc[0]['CHIP']

        # Mapping must be a positive or negative label
        if value not in (positive_label, negative_label):
            raise ValueError(f"Unexpected CHIP value `{value}` for {sample_id}")

        chip_map[sample_id] = value == positive_label

    out = manifest.copy()
    out['chip_status'] = out['sample_id'].map(chip_map)
    n_chip = sum(chip_map.values())

    # Use above for logging

    return out


def assign_folds(manifest  : pd.DataFrame,
                 k         : int,
                 seed      : int,
                 n_pos_bins: int) -> pd.DataFrame: 
    """
    Add a `fold` column using patient-level `StratifiedGroupKFold`.

    Patients are the unit of splitting (no patient appears in two folds, 
    preventing leakage). Stratification combines CHIP status with a quantile 
    bin of the patient's vessel-positive patch count so that every fold has 
    comparable positive burden.
    """

    patients = (
        manifest[['sample_id', 'chip_status', 'patient_pos_count']]
        .drop_duplicates('sample_id')
        .reset_index(drop = True)
    )

    pos_bin = pd.qcut(patients["patient_pos_count"], q = n_pos_bins, 
                      labels = False, duplicates = "drop")
    strata  = patients["chip_status"].astype(str) + "_" + pos_bin.astype(str)
 
    splitter = StratifiedGroupKFold(n_splits = k, shuffle = True, 
                                    random_state = seed)
    fold = pd.Series(-1, index = patients.index)

    for i, (_, val_idx) in enumerate(
        splitter.split(patients, strata, groups = patients["sample_id"])
    ):
        fold.iloc[val_idx] = i
    patients["fold"] = fold
 
    burden = patients.groupby("fold")["patient_pos_count"].sum()
    for f, count in burden.items():
        ratio = count / (burden.sum() / k)
        #logger.info("Fold %s: %d positives (%.2fx expected)", f, count, ratio)
        if ratio > 2.0 or ratio < 0.5:
            #logger.warning("Fold %s deviates >2x from expected positive burden", f)
 
    out = manifest.drop(columns=["fold"], errors="ignore")
    out["fold"] = (
        out["sample_id"]
        .map(patients.set_index("sample_id")["fold"])
        .astype(int)
    )

    return out

# [END]