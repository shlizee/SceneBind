#!/usr/bin/env python3
"""Unified spatial bin constants and remapping functions.

ALL modalities use the same spatial classification bins:
  - Azimuth:   14 classes (behind merged, symmetric)
  - Elevation:  5 classes
  - Distance:   4 classes [0,1.5), [1.5,5), [5,10), [10,+∞)

This matches the crossmodal_av_finetune unified system.
"""

# ─── Unified azimuth bins (14 classes) ─────────────────────────
DETR_AZI_BIN_EDGES = [
    -180,
    -170,
    -150,
    -120,
    -90,
    -60,
    -30,
    -10,
    10,
    30,
    60,
    90,
    120,
    150,
    170,
    180,
]
NUM_AZI_CLASSES = 14

# ─── Unified elevation bins (5 classes) ────────────────────────
DETR_ELEV_BIN_EDGES = [-90, -30, -10, 10, 30, 90]
NUM_ELEV_CLASSES = 5

# ─── Unified distance bins (4 classes) ─────────────────────────
# Used by ALL modalities (audio, visual, text, crossmodal)
DISTANCE_BINS = [1.5, 5, 10]
NUM_DIST_CLASSES = 4

# ─── Audio format constants ───────────────────────────────────
TARGET_SR = 32000
TARGET_DURATION = 10
TARGET_SAMPLES = TARGET_SR * TARGET_DURATION  # 320000
SOURCE_SR = 48000
SOURCE_DURATION = 2


def remap_azi_to_detr(azi_value: float) -> int:
    """Map raw azimuth value to unified 14-class azimuth bin.

    Class 0 = behind: merge [-180,-170) ∪ [170,180] (wrap-around).
    Classes 1-13 = symmetric bins from -170 to 170.
    """
    if azi_value >= 170.0 or azi_value < -170.0:
        return 0
    inner_bins = [-170, -150, -120, -90, -60, -30, -10, 10, 30, 60, 90, 120, 150, 170]
    for i in range(len(inner_bins) - 1):
        if azi_value < inner_bins[i + 1]:
            return i + 1
    return 13


def remap_elev_to_detr(elev_value: float) -> int:
    """Map raw elevation value to unified 5-class elevation bin."""
    for i in range(len(DETR_ELEV_BIN_EDGES) - 1):
        if elev_value < DETR_ELEV_BIN_EDGES[i + 1]:
            return min(i, NUM_ELEV_CLASSES - 1)
    return NUM_ELEV_CLASSES - 1


def distance_to_class(dist_m: float) -> int:
    """Map raw distance (meters) to unified 4-class distance bin.

    Classes: [0,1.5), [1.5,5), [5,10), [10,+∞)
    """
    for i in range(len(DISTANCE_BINS)):
        if dist_m < DISTANCE_BINS[i]:
            return i
    return len(DISTANCE_BINS)


def azimuth_to_class(azi: float) -> int:
    """Map target-convention azimuth (-180 to 180) to 14 classes.

    Class 0 = behind: [-180,-170) ∪ [170,180]  (merged wrap-around)
    Classes 1-13 = symmetric bins from -170 to 170
    """
    if azi >= 170.0 or azi < -170.0:
        return 0
    inner_bins = [-170, -150, -120, -90, -60, -30, -10, 10, 30, 60, 90, 120, 150, 170]
    for i in range(len(inner_bins) - 1):
        if azi < inner_bins[i + 1]:
            return i + 1
    return 13


def flip_azimuth_class(azi_class: int) -> int:
    """Mirror azimuth class for horizontal flip augment."""
    if azi_class == 0:
        return 0
    return 14 - azi_class


def elevation_to_class(elev: float) -> int:
    """Map elevation to unified 5-class bin."""
    bins = DETR_ELEV_BIN_EDGES
    for i in range(len(bins) - 1):
        if elev < bins[i + 1]:
            return i
    return len(bins) - 2


# Legacy alias for backward compatibility with av_dataset.py
vis_distance_to_class = distance_to_class
