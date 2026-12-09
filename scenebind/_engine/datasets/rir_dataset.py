#!/usr/bin/env python3
"""
RIR Multi-Source Dataset for spatial audio pretraining.

Creates multi-source spatialized audio on-the-fly by:
1. Picking a scene and clustering RIR entries by agent (listener) location
2. Sampling N (2-3) entries with diverse azimuth/elevation/distance
3. Loading dry VGGSound wavs for each source category
4. Convolving each wav with its binaural RIR → summing to create mixture
5. Returning: binaural audio, per-source text embeddings, per-source spatial labels

Semantic annotations describe the VGGSound audio SOURCE, not the RIR room.
The RIR only provides the spatial impulse response (binaural encoding).

Azimuth convention: -180 to 180 degrees (0 = front, negative = left, positive = right)
Elevation: -70 to 35 degrees
Distance: 0.5 to 3.9 meters
"""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from scipy import signal as scipy_signal
from torch.utils.data import Dataset

from .audio_utils import load_tensor_mmap

# ==================== Spatial Bin Definitions ====================
# Full 360° azimuth bins: behind(-180~-170 & 170~180 merged), then symmetric bins
# Target convention: 0=front, 90=right, -90=left, ±180=behind
# Classes: 0=behind, 1=-170~-150, 2=-150~-120, 3=-120~-90,
#          4=-90~-60, 5=-60~-30, 6=-30~-10, 7=-10~10(front),
#          8=10~30, 9=30~60, 10=60~90, 11=90~120, 12=120~150, 13=150~170
NUM_AZIMUTH_CLASSES = 14

# Elevation: 5 classes
ELEVATION_BINS = [-90, -30, -10, 10, 30, 90]
NUM_ELEVATION_CLASSES = len(ELEVATION_BINS) - 1

# Distance: 4 classes [0,1.5), [1.5,5), [5,10), [10,+∞) — unified with visual system
DISTANCE_BINS = [1.5, 5, 10]
NUM_DISTANCE_CLASSES = len(DISTANCE_BINS) + 1

RIR_SAMPLE_RATE = 32000
AUDIO_LENGTH = 10  # seconds (tensor length; actual dry content is DRY_CONTENT_SECONDS)
DRY_CONTENT_SECONDS = 2  # random-crop VGGSound to 2s to match binaural data density
MAX_SOURCES = 3


def rir_azimuth_to_target(rir_azi):
    """Convert RIR azimuth convention to target convention.

    RIR:    0=right, 90=front, 180=left, -90=behind
    Target: 0=front, 90=right, -90=left, ±180=behind

    Formula: target = 90 - rir_azi, wrapped to [-180, 180]
    """
    target = 90.0 - rir_azi
    if target > 180.0:
        target -= 360.0
    elif target < -180.0:
        target += 360.0
    return target


def azimuth_to_class(azi):
    """Map target-convention azimuth (-180 to 180) to 14 classes.

    Class 0 = behind: [-180, -170) ∪ [170, 180] (merged wrap-around)
    Classes 1-13 = symmetric bins from -170 to 170
    """
    if azi >= 170.0 or azi < -170.0:
        return 0
    inner_bins = [-170, -150, -120, -90, -60, -30, -10, 10, 30, 60, 90, 120, 150, 170]
    for i in range(len(inner_bins) - 1):
        if azi < inner_bins[i + 1]:
            return i + 1
    return 13


def elevation_to_class(elev):
    for i in range(len(ELEVATION_BINS) - 1):
        if elev < ELEVATION_BINS[i + 1]:
            return i
    return len(ELEVATION_BINS) - 2


def distance_to_class(dist):
    for i in range(len(DISTANCE_BINS)):
        if dist < DISTANCE_BINS[i]:
            return i
    return len(DISTANCE_BINS)


def normalize_audio(audio_data, target_dBFS=-14.0):
    """Normalize audio to target dBFS level."""
    rms = np.sqrt(np.mean(audio_data**2))
    if rms == 0:
        return audio_data
    current_dBFS = 20 * np.log10(rms)
    gain_dB = target_dBFS - current_dBFS
    gain_linear = 10 ** (gain_dB / 20)
    return audio_data * gain_linear


# ==================== Scene-Location Index ====================


def build_scene_location_clusters(
    metadata: Dict,
    location_radius: float = 2.0,
    min_cluster_size: int = 3,
) -> List[Dict]:
    """Group RIR entries by scene, then cluster by agent (listener) location.

    Within each scene, entries with agent_location within `location_radius`
    meters of each other are grouped into a cluster. This ensures all sources
    in a mixture are heard from approximately the same listener position.

    Args:
        metadata: dict of entry_key -> entry_data from train.json/test.json
        location_radius: max distance between agent locations in a cluster
        min_cluster_size: minimum entries per cluster to be usable

    Returns:
        List of cluster dicts, each with 'scene', 'entries' (list of (key, entry))
    """
    # Group by scene
    scene_index = defaultdict(list)
    for key, entry in metadata.items():
        scene_index[entry["scene_name"]].append((key, entry))

    clusters = []
    for scene_name, entries in scene_index.items():
        positions = np.array([e["agent_location"] for _, e in entries])
        used = set()

        for i in range(len(entries)):
            if i in used:
                continue
            cluster_entries = [entries[i]]
            used.add(i)
            pos_i = positions[i]

            for j in range(i + 1, len(entries)):
                if j in used:
                    continue
                dist = np.linalg.norm(positions[j] - pos_i)
                if dist < location_radius:
                    cluster_entries.append(entries[j])
                    used.add(j)

            if len(cluster_entries) >= min_cluster_size:
                clusters.append({"scene": scene_name, "entries": cluster_entries})

    return clusters


def select_diverse_sources(
    cluster_entries: List[Tuple[str, Dict]],
    n_sources: int,
) -> List[Tuple[str, Dict]]:
    """Select N entries with diverse spatial coverage from one cluster.

    Strategy: pick first source randomly, then greedily pick the next source
    that maximizes minimum weighted angular distance to already-selected.
    Azimuth weighted 2x more than elevation and distance for front/back diversity.

    Args:
        cluster_entries: list of (key, entry) from one cluster
        n_sources: number of sources to select

    Returns:
        List of (key, entry) tuples
    """
    if len(cluster_entries) <= n_sources:
        return cluster_entries[:n_sources]

    selected = [random.choice(cluster_entries)]

    for _ in range(n_sources - 1):
        candidates = [e for e in cluster_entries if e not in selected]
        if not candidates:
            break

        # Sample up to 50 candidates for efficiency
        sample_candidates = random.sample(candidates, min(50, len(candidates)))

        best_score, best_entry = -1, None
        for entry in sample_candidates:
            _, e = entry
            # Weighted distance to closest already-selected source
            min_dist = min(
                2.0 * abs(e["azimuth"] - s[1]["azimuth"]) / 180.0
                + 1.0 * abs(e["elevation"] - s[1]["elevation"]) / 70.0
                + 1.0 * abs(e["distance"] - s[1]["distance"]) / 3.4
                for s in selected
            )
            if min_dist > best_score:
                best_score = min_dist
                best_entry = entry

        if best_entry:
            selected.append(best_entry)

    return selected


# ==================== Dataset ====================


class RIRMultiSourceDataset(Dataset):
    """Dataset that creates multi-source spatialized audio from VGGSound + RIR.

    Each sample:
    - Picks a scene cluster (same room, similar listener position)
    - Samples 2-4 RIR entries with diverse spatial coverage
    - Loads dry VGGSound wavs (one per source category)
    - Convolves each wav with its binaural RIR
    - Sums convolved signals to create mixture
    - Returns: binaural audio, per-source text embeddings + spatial labels

    The text embeddings describe the VGGSound audio source content.
    The spatial labels (azi/ele/dist) come from the RIR entry.

    For validation: set fixed_seed to generate reproducible samples.
    """

    def __init__(
        self,
        split: str = "train",
        rir_dir: str = None,
        vggsound_dir: str = None,
        text_emb_path: Optional[str] = None,
        secondary_text_emb_path: Optional[str] = None,
        max_sources: int = MAX_SOURCES,
        min_sources: int = 2,
        sample_rate: int = RIR_SAMPLE_RATE,
        audio_length: int = AUDIO_LENGTH,
        location_radius: float = 2.0,
        source_distribution: Optional[List[float]] = None,
        max_slots: int = 10,
        fixed_seed: Optional[int] = None,
        fixed_length: Optional[int] = None,
        flip_augment: bool = True,
        flip_prob: float = 0.5,
        random_category: bool = False,
        random_category_prob: float = 1.0,
    ):
        """
        Args:
            split: 'train' or 'test'
            rir_dir: path to annotation_for_rir directory
            vggsound_dir: path to VGGSound wav directory
            text_emb_path: path to cached SigLIP2 source text embeddings
            max_sources: max sources per mixture
            min_sources: min sources per mixture
            sample_rate: target sample rate (32kHz for RIR convolution)
            audio_length: audio length in seconds
            location_radius: max agent location distance for clustering
            source_distribution: probability of [1, 2, 3, 4] sources
            max_slots: max slots for padding (must match DETR n_slots)
            fixed_seed: if set, use deterministic sampling per idx (for validation)
            fixed_length: if set, override dataset length
            flip_augment: apply L/R channel flip augmentation (train only)
            flip_prob: probability of flipping per sample
            random_category: if True, randomly select category from pool instead of using RIR annotation
            random_category_prob: probability of using random category (allows hybrid mode)
        """
        self.split = split
        self.rir_dir = Path(rir_dir)
        self.vggsound_dir = Path(vggsound_dir)
        self.sample_rate = sample_rate
        self.audio_length = audio_length
        self.target_samples = sample_rate * audio_length
        self.dry_content_samples = sample_rate * DRY_CONTENT_SECONDS
        self.max_sources = max_sources
        self.min_sources = min_sources
        self.max_slots = max_slots
        self.is_train = split == "train"
        self.fixed_seed = fixed_seed
        self.fixed_length = fixed_length
        self.flip_augment = flip_augment and self.is_train
        self.flip_prob = flip_prob
        self.random_category = random_category and self.is_train
        self.random_category_prob = random_category_prob
        self.all_categories = None

        # Source count distribution: 20% single, 45% double, 35% triple
        if source_distribution is None:
            self.source_distribution = [0.20, 0.45, 0.35]
        else:
            self.source_distribution = source_distribution

        # Load RIR annotations
        anno_path = self.rir_dir / f"{split}.json"
        with open(anno_path, "r") as f:
            self.metadata = json.load(f)
        print(f"[RIR {split}] Loaded {len(self.metadata)} entries from {anno_path}")

        # Load VGGSound category-to-file mapping
        cat2file_path = self.rir_dir / "vggsound_category2file_train.json"
        with open(cat2file_path, "r") as f:
            self.cat2file = json.load(f)
        print(f"[RIR {split}] VGGSound categories: {len(self.cat2file)}")

        # Load cached SigLIP2 source text embeddings
        if text_emb_path is None:
            text_emb_path = self.rir_dir / "text_embeddings" / "rir_source_text_embs.pt"
        text_cache = load_tensor_mmap(str(text_emb_path), weights_only=False)
        self.category_embs = text_cache["category_embs"]  # [N_cat, D]
        self.cat_to_idx = text_cache["cat_to_idx"]
        self.embed_dim = text_cache["embed_dim"]
        print(
            f"[RIR {split}] Source text emb dim: {self.embed_dim}, categories: {len(self.cat_to_idx)}"
        )

        self.secondary_category_embs = None
        self.secondary_cat_to_idx = {}
        self.secondary_embed_dim = None
        if secondary_text_emb_path is not None:
            secondary_cache = load_tensor_mmap(
                str(secondary_text_emb_path), weights_only=False
            )
            self.secondary_category_embs = secondary_cache["category_embs"]
            self.secondary_cat_to_idx = secondary_cache["cat_to_idx"]
            self.secondary_embed_dim = secondary_cache["embed_dim"]
            print(
                f"[RIR {split}] Secondary source text emb dim: "
                f"{self.secondary_embed_dim}, categories: {len(self.secondary_cat_to_idx)}"
            )

        # Build list of all categories for random selection
        self.all_categories = list(self.cat2file.keys())
        if self.random_category:
            print(
                f"[RIR {split}] Random category enabled: prob={random_category_prob}, "
                f"pool size={len(self.all_categories)}"
            )

        # Build scene-location clusters
        self.clusters = build_scene_location_clusters(
            self.metadata,
            location_radius=location_radius,
            min_cluster_size=max(min_sources, 2),
        )
        total_entries = sum(len(c["entries"]) for c in self.clusters)
        print(
            f"[RIR {split}] Built {len(self.clusters)} clusters "
            f"({total_entries} entries, location_radius={location_radius}m)"
        )

        # Weight clusters by size for sampling
        self.cluster_weights = [len(c["entries"]) for c in self.clusters]
        total_weight = sum(self.cluster_weights)
        self.cluster_weights = [w / total_weight for w in self.cluster_weights]

        # Virtual epoch length
        if fixed_length is not None:
            self._epoch_length = fixed_length
        elif self.is_train:
            self._epoch_length = len(self.metadata)
        else:
            self._epoch_length = min(len(self.metadata), 1800)

    def set_random_category_prob(self, prob: float):
        """Update random category probability for curriculum learning.

        Args:
            prob: New probability value in [0, 1]. 0 = always use annotation category,
                  1 = always use random category.
        """
        self.random_category_prob = max(0.0, min(1.0, prob))
        return self.random_category_prob

    def __len__(self):
        return self._epoch_length

    def _sample_n_sources(self) -> int:
        """Sample number of sources based on distribution."""
        choices = list(range(1, len(self.source_distribution) + 1))
        return random.choices(choices, weights=self.source_distribution, k=1)[0]

    def _load_dry_audio(
        self,
        category_underscore: str,
        wav_filename: str = None,
        use_random_category: bool = False,
    ) -> Tuple[np.ndarray, str, str]:
        """Load a dry VGGSound wav for a given source category.

        For train: randomly pick from category's wav list.
        For train + random_category: randomly pick category, then wav.
        For test: use the specific wav filename from annotation.

        Args:
            category_underscore: category name from RIR annotation
            wav_filename: specific wav file (for test mode)
            use_random_category: if True, ignore category_underscore and pick random

        Returns:
            Tuple of (waveform [T], category_used)
        """
        category_used = category_underscore

        if wav_filename:
            # Test mode: use specific wav file
            wav_path = self.vggsound_dir / wav_filename
        elif use_random_category and self.all_categories:
            # Random category mode: pick random category from entire pool
            category_used = random.choice(self.all_categories)
            wav_list = self.cat2file[category_used]
            wav_filename = random.choice(wav_list)
            wav_path = self.vggsound_dir / wav_filename
        elif category_underscore in self.cat2file:
            # Original mode: fixed category, random wav
            wav_list = self.cat2file[category_underscore]
            wav_filename = random.choice(wav_list)
            wav_path = self.vggsound_dir / wav_filename
        else:
            return np.zeros(self.target_samples, dtype=np.float32), category_used, ""
        try:
            waveform, sr = sf.read(str(wav_path), dtype="float32")
        except Exception:
            return np.zeros(self.target_samples, dtype=np.float32), category_used, str(wav_path)

        # Convert to mono if stereo
        if len(waveform.shape) > 1:
            waveform = waveform[:, 0]

        # Resample to RIR sample rate if needed
        if sr != self.sample_rate:
            waveform = scipy_signal.resample_poly(waveform, self.sample_rate, sr)

        # Normalize
        waveform = normalize_audio(waveform, -14.0)

        # Random-crop to DRY_CONTENT_SECONDS (2s) to match binaural data density.
        # Spatial labels describe static geometry, so any crop is equally valid.
        # Validation: always take the first 2s for deterministic behavior.
        if len(waveform) > self.dry_content_samples:
            if self.is_train:
                max_start = len(waveform) - self.dry_content_samples
                start = random.randint(0, max_start)
            else:
                start = 0
            waveform = waveform[start : start + self.dry_content_samples]

        return waveform, category_used, str(wav_path)

    def _sample_dry_audio_metadata(
        self,
        category_underscore: str,
        wav_filename: str = None,
        use_random_category: bool = False,
    ) -> Tuple[str, str]:
        category_used = category_underscore
        if wav_filename:
            wav_path = self.vggsound_dir / wav_filename
        elif use_random_category and self.all_categories:
            category_used = random.choice(self.all_categories)
            wav_list = self.cat2file[category_used]
            wav_filename = random.choice(wav_list)
            wav_path = self.vggsound_dir / wav_filename
        elif category_underscore in self.cat2file:
            wav_list = self.cat2file[category_underscore]
            wav_filename = random.choice(wav_list)
            wav_path = self.vggsound_dir / wav_filename
        else:
            return category_used, ""
        return category_used, str(wav_path)

    def _convolve_with_rir(self, dry_audio: np.ndarray, rir_path: str) -> np.ndarray:
        """Convolve mono dry audio with binaural RIR.

        Args:
            dry_audio: mono waveform [T]
            rir_path: path to .npy RIR file, shape [2, T_rir]

        Returns:
            binaural audio [2, target_samples]
        """
        # Resolve relative path
        full_rir_path = str(self.rir_dir / rir_path.lstrip("./"))
        try:
            rir = np.load(full_rir_path, mmap_mode="r")  # [2, T_rir]
        except Exception:
            return np.zeros((2, self.target_samples), dtype=np.float32)

        dry_tensor = torch.tensor(dry_audio, dtype=torch.float32).unsqueeze(0)  # [1, T]
        rir_tensor = torch.tensor(rir, dtype=torch.float32)  # [2, T_rir]

        # Convolve each RIR channel with the mono dry audio
        convolved = torchaudio.functional.fftconvolve(
            dry_tensor, rir_tensor, mode="full"
        )  # [2, T_conv]

        # Truncate to target length
        convolved = convolved[:, : self.target_samples].numpy()

        # Pad if shorter
        if convolved.shape[1] < self.target_samples:
            pad = np.zeros(
                (2, self.target_samples - convolved.shape[1]), dtype=np.float32
            )
            convolved = np.concatenate([convolved, pad], axis=1)

        return convolved

    def __getitem__(self, idx):
        """Create a multi-source spatialized audio sample.

        Returns dict with:
            source: 'rir'
            has_spatial: True
            audio_wav: [2, target_samples] binaural mixture
            n_sources: number of active sources
            text_embs: [max_slots, embed_dim] per-source SigLIP2 embeddings (padded)
            source_mask: [max_slots] bool, True for active sources
            azi_labels: [max_slots] azimuth class per source
            elev_labels: [max_slots] elevation class per source
            dist_labels: [max_slots] distance class per source
            azi_values: [max_slots] continuous azimuth
            elev_values: [max_slots] continuous elevation
            dist_values: [max_slots] continuous distance
        """
        # For validation: use fixed seed per idx for reproducible samples
        if self.fixed_seed is not None:
            random.seed(self.fixed_seed + idx)

        # Sample number of sources
        n_sources = self._sample_n_sources()

        # Pick a cluster and select diverse sources
        cluster_idx = random.choices(
            range(len(self.clusters)), weights=self.cluster_weights, k=1
        )[0]
        cluster = self.clusters[cluster_idx]

        selected = select_diverse_sources(cluster["entries"], n_sources)
        n_sources = len(selected)  # might be less if cluster too small

        # Process each source: load dry wav, convolve with RIR
        mixture = np.zeros((2, self.target_samples), dtype=np.float32)
        text_embs = torch.zeros(self.max_slots, self.embed_dim)
        secondary_text_embs = None
        if self.secondary_category_embs is not None:
            secondary_text_embs = torch.zeros(
                self.max_slots, self.secondary_embed_dim
            )
        source_mask = torch.zeros(self.max_slots, dtype=torch.bool)
        azi_labels = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels = torch.zeros(self.max_slots, dtype=torch.long)
        azi_values = torch.zeros(self.max_slots, dtype=torch.float32)
        elev_values = torch.zeros(self.max_slots, dtype=torch.float32)
        dist_values = torch.zeros(self.max_slots, dtype=torch.float32)

        for i, (key, entry) in enumerate(selected):
            if i >= self.max_slots:
                break

            # Determine if using random category for this source
            use_random = (
                self.random_category and random.random() < self.random_category_prob
            )

            # Load dry audio source from VGGSound
            category = entry.get("category", "")
            wav_file = entry.get("wav", None)  # test entries have specific wav
            dry_audio, category_used, wav_path = self._load_dry_audio(
                category, wav_file, use_random_category=use_random
            )

            # Convolve with binaural RIR
            rir_path = entry["rir"]
            convolved = self._convolve_with_rir(dry_audio, rir_path)
            mixture += convolved

            # Source text embedding (VGGSound category description)
            # Use category_used (may be randomly selected) for text embedding lookup
            # Convert underscore to space: cat2file uses "dog_barking", cat_to_idx uses "dog barking"
            category_for_emb = category_used.replace("_", " ")
            if category_for_emb in self.cat_to_idx:
                text_embs[i] = self.category_embs[self.cat_to_idx[category_for_emb]]
            else:
                # Fallback to original annotation if random category not in embeddings
                anno = entry.get("semantic_anno", "")
                if anno in self.cat_to_idx:
                    text_embs[i] = self.category_embs[self.cat_to_idx[anno]]
            if secondary_text_embs is not None:
                if category_for_emb in self.secondary_cat_to_idx:
                    secondary_text_embs[i] = self.secondary_category_embs[
                        self.secondary_cat_to_idx[category_for_emb]
                    ]
                else:
                    anno = entry.get("semantic_anno", "")
                    if anno in self.secondary_cat_to_idx:
                        secondary_text_embs[i] = self.secondary_category_embs[
                            self.secondary_cat_to_idx[anno]
                        ]
            source_mask[i] = True

            # Spatial labels — convert RIR azimuth convention to target convention
            azi = rir_azimuth_to_target(entry["azimuth"])
            elev = entry["elevation"]
            dist = entry["distance"]
            azi_labels[i] = azimuth_to_class(azi)
            elev_labels[i] = elevation_to_class(elev)
            dist_labels[i] = distance_to_class(dist)
            azi_values[i] = azi
            elev_values[i] = elev
            dist_values[i] = dist

        # Normalize mixture
        mixture = normalize_audio(mixture, -14.0)

        # Convert to tensor [2, T]
        audio_wav = torch.tensor(mixture, dtype=torch.float32)

        # Ensure correct length
        if audio_wav.shape[1] < self.target_samples:
            audio_wav = F.pad(audio_wav, (0, self.target_samples - audio_wav.shape[1]))
        elif audio_wav.shape[1] > self.target_samples:
            audio_wav = audio_wav[:, : self.target_samples]

        # Flip augmentation: swap L/R channels + negate azimuth for ALL sources
        # In target convention (0=front), flip = negate azimuth
        apply_flip = self.flip_augment and random.random() < self.flip_prob
        if apply_flip:
            audio_wav = torch.flip(audio_wav, dims=[0])  # swap L/R channels
            for i in range(n_sources):
                if not source_mask[i]:
                    break
                flipped_azi = -azi_values[i].item()
                azi_values[i] = flipped_azi
                azi_labels[i] = azimuth_to_class(flipped_azi)

        out = {
            "source": "rir",
            "has_spatial": True,
            "audio_wav": audio_wav,
            "n_sources": n_sources,
            "text_embs": text_embs,
            "source_mask": source_mask,
            "azi_labels": azi_labels,
            "elev_labels": elev_labels,
            "dist_labels": dist_labels,
            "azi_values": azi_values,
            "elev_values": elev_values,
            "dist_values": dist_values,
        }
        if secondary_text_embs is not None:
            out["secondary_text_embs"] = secondary_text_embs
        return out


def rir_collate_fn(batch):
    """Collate RIR samples into a batch."""
    return {
        "source": "rir",
        "has_spatial": True,
        "audio_wav": torch.stack([s["audio_wav"] for s in batch]),
        "n_sources": torch.tensor([s["n_sources"] for s in batch]),
        "text_embs": torch.stack([s["text_embs"] for s in batch]),
        "source_mask": torch.stack([s["source_mask"] for s in batch]),
        "azi_labels": torch.stack([s["azi_labels"] for s in batch]),
        "elev_labels": torch.stack([s["elev_labels"] for s in batch]),
        "dist_labels": torch.stack([s["dist_labels"] for s in batch]),
        "azi_values": torch.stack([s["azi_values"] for s in batch]),
        "elev_values": torch.stack([s["elev_values"] for s in batch]),
        "dist_values": torch.stack([s["dist_values"] for s in batch]),
        **(
            {"secondary_text_embs": torch.stack([s["secondary_text_embs"] for s in batch])}
            if "secondary_text_embs" in batch[0]
            else {}
        ),
    }


class CachedRIRValDataset(Dataset):
    """Fixed RIR validation set cached to disk for consistency.

    On first call, generates N samples using RIRMultiSourceDataset with fixed
    seed, saves all tensors to cache_path. On subsequent calls, loads from disk.
    Guarantees identical val samples across runs, code changes, and resumptions.
    """

    def __init__(self, cache_path, generator_dataset=None, n_samples=1000, seed=42):
        """
        Args:
            cache_path: path to save/load cached val set
            generator_dataset: RIRMultiSourceDataset to generate from (only needed on first run)
            n_samples: number of val samples
            seed: random seed for generation
        """
        self.cache_path = Path(cache_path)

        if self.cache_path.exists():
            print(f"[RIR Val] Loading cached val set from {self.cache_path}")
            self.data = torch.load(
                str(self.cache_path), map_location="cpu", weights_only=False
            )
            print(f"[RIR Val] Loaded {len(self.data['audio_wavs'])} samples")
        else:
            assert (
                generator_dataset is not None
            ), "generator_dataset required on first run"
            print(
                f"[RIR Val] Generating {n_samples} fixed val samples (seed={seed})..."
            )

            random.seed(seed)
            samples = []
            for i in range(n_samples):
                random.seed(seed + i)
                s = generator_dataset[i]
                samples.append(s)
                if (i + 1) % 100 == 0:
                    print(f"  Generated {i+1}/{n_samples}")

            self.data = {
                "audio_wavs": torch.stack([s["audio_wav"] for s in samples]),
                "n_sources": torch.tensor([s["n_sources"] for s in samples]),
                "text_embs": torch.stack([s["text_embs"] for s in samples]),
                "source_mask": torch.stack([s["source_mask"] for s in samples]),
                "azi_labels": torch.stack([s["azi_labels"] for s in samples]),
                "elev_labels": torch.stack([s["elev_labels"] for s in samples]),
                "dist_labels": torch.stack([s["dist_labels"] for s in samples]),
                "azi_values": torch.stack([s["azi_values"] for s in samples]),
                "elev_values": torch.stack([s["elev_values"] for s in samples]),
                "dist_values": torch.stack([s["dist_values"] for s in samples]),
            }

            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.data, str(self.cache_path))
            print(
                f"[RIR Val] Saved to {self.cache_path} ({self.cache_path.stat().st_size / 1024 / 1024:.1f} MB)"
            )

    def __len__(self):
        return len(self.data["audio_wavs"])

    def __getitem__(self, idx):
        return {
            "source": "rir",
            "has_spatial": True,
            "audio_wav": self.data["audio_wavs"][idx],
            "n_sources": self.data["n_sources"][idx].item(),
            "text_embs": self.data["text_embs"][idx],
            "source_mask": self.data["source_mask"][idx],
            "azi_labels": self.data["azi_labels"][idx],
            "elev_labels": self.data["elev_labels"][idx],
            "dist_labels": self.data["dist_labels"][idx],
            "azi_values": self.data["azi_values"][idx],
            "elev_values": self.data["elev_values"][idx],
            "dist_values": self.data["dist_values"][idx],
        }
