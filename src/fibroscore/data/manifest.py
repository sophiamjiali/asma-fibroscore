# ==============================================================================
# File    : manifest.py
# Purpose : Ingestion and processing of the patch manifest
#
# Author  : Sophia Mengjia Li
# Created : 2026-12-02
# ==============================================================================

from __future__ import annotations

import json
import logging

import pandas as pd

from pathlib import Path

logger = logging.getLogger(__name__)

JOIN_KEY         = ["sample_id", "patch_name"]
QC_COLUMNS       = ["tissue_ratio", "lap_variance", "dark_ratio", "pen_ratio"]
MANIFEST_COLUMNS = ["patch_id", "sample_id", "original_id", "patch_name",
                    "vessel_mask", "tissue_mask", "chip_status", "has_vessel", 
                    "vessel_pixel_count", "passes_tissue", "passes_artifact", 
                    "include", "patient_pos_count", "fold"]
TRAINING_COLUMNS = ["patch_id", "sample_id", "patch_name", "vessel_mask", 
                    "tissue_mask", "has_vessel", "chip_status", "fold"]


# =====| Helper Definitions |===================================================

def make_patch_id(sample_id: pd.Series, patch_name: pd.Series) -> pd.Series:
    """Build patch ID as the standardized form {sample_id}/{patch_name}."""
    return sample_id.astype(str) + "/" + patch_name.astype(str)


def require_columns(df     : pd.DataFrame, 
                    columns: list[str], 
                    name   : str = "table") -> None:
    """Enforce that the dataframe contains all listed columns."""
    missing = [c for c in columns if c not in df.columns]
    if missing: 
        raise ValueError(f"{name} is missing required columns: {missing}")


# =====| Building |=============================================================

def sanitize_names(src_dir: Path) -> dict[str, str]:
    """Map each raw sample folder name to a white-space fre `sample_id`."""
    mapping = {p.name: p.name.replace(' ', '_') 
               for p in sorted(src_dir.iterdir()) if p.is_dir()}
    return mapping

def build_patch_manifest(src_dir     : Path, 
                         name_mapping: dict[str, str]) -> pd.DataFrame:
    """
    Scan raw images ('*_raw.png'); filtering and labeling columns are 
    initialized as empty and populated in subsequent preprocessing steps.
    """

    # Extract all available records from the source directory
    records = [
        {'sample_id': sid, 'original_id': orig, 'patch_name': p.name}
        for orig, sid in name_mapping.items()
        for p in sorted((src_dir / orig).glob('*_raw.png'))
    ]

    # Create the patch ID column using the defined helper function
    manifest = pd.DataFrame(records).reindex(columns = MANIFEST_COLUMNS)
    manifest['patch_id'] = make_patch_id(manifest['sample_id'], 
                                         manifest['patch_name'])

    return manifest

def build_patch_stats(manifest: pd.DataFrame) -> pd.DataFrame:
    """
    Per-patch QC statistics table; initilaized as empty and populated in 
    subsequent tissue and artifact filtering steps.
    """
    stats = manifest[JOIN_KEY].copy()
    for c in QC_COLUMNS: stats[c] = float('nan')
    return stats


# =====| Merging Filter Reports |===============================================

def _merge(target: pd.DataFrame, 
           report: pd.DataFrame, 
           cols  : list[str]) -> pd.DataFrame:
    """
    Left-join `cols` from `report` onto `target` by (sample_id, patch_name).
    """
    report = report[JOIN_KEY + cols].drop_duplicates(JOIN_KEY)
    out = (target.drop(columns = cols, errors = "ignore")
                 .merge(report, on = JOIN_KEY, how = "left"))

    return (out[[c for c in target.columns if c not in cols] + cols]
                .reindex(columns = target.columns))


def update_vessel_report(manifest: pd.DataFrame, 
                         report  : pd.DataFrame) -> pd.DataFrame:
    return _merge(
        target = manifest, 
        report = report, 
        cols   = ['vessel_mask', 'has_vessel', 'vessel_pixel_count', 
                  'patient_pos_count']
    )


def update_tissue_report(manifest: pd.DataFrame, 
                         stats   : pd.DataFrame,
                         report  : pd.DataFrame
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = _merge(manifest, report, ['passes_tissue', 'tissue_mask'])
    manifest['include'] = manifest['passes_tissue']
    stats = _merge(stats, report, ['tissue_ratio'])
    return manifest, stats


def update_artifact_report(manifest: pd.DataFrame,
                           stats: pd.DataFrame,
                           report: pd.DataFrame
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = _merge(manifest, report, ['passes_artifact'])
    
    # Keep patches if it passes both tissue detection AND artifact filtering
    keep = (manifest['include'].fillna(False).astype(bool) & 
            manifest['passes_artifact'].fillna(False).astype(bool))
    manifest['include'] = keep

    stats = _merge(stats, report, ['lap_variance', 'dark_ratio', 'pen_ratio'])
    return manifest, stats


# =====| Persistence |==========================================================

def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    df.to_csv(path, index = False)


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype = {'sample_id': str, 'patch_name': str})
    require_columns(
        df      = df,
        columns = ['patch_id', 'sample_id', 'patch_name', 'include'],
        name    = 'manifest'
    )
    return df


def load_training_manifest(path: Path) -> pd.DataFrame:
    """Included patches with fold assignments and labels."""

    # Enforce necessary columns for the loaded manifest
    df = load_manifest(path)
    df = df[df['include'].astype(bool)].reset_index(drop = True)
    require_columns(df, TRAINING_COLUMNS, "training manifest")

    # Enforce fold assignment is complete for all rows
    if df['fold'].isna().any():
        raise ValueError(
            "Some included patches have no fold; run `chipstroma prepare` first"
        )
    df['fold'] = df['fold'].astype(int)

    return df


def save_name_mapping(mapping: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.writetext(json.dumps(mapping, indent = 2))


def load_name_mapping(path: Path) -> dict[str, str]:
    return json.loads(Path(path).read_text())


def raw_sample_id(name_mapping: dict[str, str], sample_id: str) -> str:
    """Invert the sanitization mapping (sanitized -> raw folder name)."""
    inverse = {v: k for k, v in name_mapping.items()}
    return inverse[sample_id]

# [END]