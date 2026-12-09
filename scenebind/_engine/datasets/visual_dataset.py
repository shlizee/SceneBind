#!/usr/bin/env python3
"""Data2Sample visual dataset. Copied from visual_detr_pretrain.py (dataset class only).

Uses local spatial_bins and audio_utils for shared functions.
"""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .audio_utils import build_or_load_path_index, load_tensor_mmap
from .spatial_bins import (
    azimuth_to_class,
    elevation_to_class,
    flip_azimuth_class,
    vis_distance_to_class,
)

UNRELIABLE_DIST_METERS = 2.0
COCO_CENTER_HFOV_DEG = 120.0
COCO_CENTER_VFOV_DEG = 90.0


def _resolve_data_path(data_dir: Path, rel_path: str, default_subdir: str) -> Path:
    """Resolve either legacy bare filenames or newer prefixed dataset paths."""
    p = Path(rel_path)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == default_subdir:
        return data_dir / p
    return data_dir / default_subdir / p


def _resolve_split_json(json_root: Path, split: str) -> Path:
    """Prefer {split}_dedup.json when present, else fall back to {split}.json."""
    dedup = json_root / f"{split}_dedup.json"
    if dedup.exists():
        return dedup
    return json_root / f"{split}.json"


def _bbox_center_to_angles(bbox, width, height):
    x, y, w, h = bbox
    cx = (x + 0.5 * w) / max(float(width), 1.0)
    cy = (y + 0.5 * h) / max(float(height), 1.0)
    azi = (cx - 0.5) * COCO_CENTER_HFOV_DEG
    elev = (0.5 - cy) * COCO_CENTER_VFOV_DEG
    return float(azi), float(elev)


class Data2SampleVisualDataset(Dataset):
    """Clip-level visual dataset for DETR-style training.

    Each sample = one clip with its visual events (visual_only + audio_visual).
    Returns pre-cached SigLIP2 visual trunk features + per-event GT.
    """

    def __init__(
        self,
        data_dir,
        feat_dir=None,
        json_dir=None,
        split="train",
        max_slots=10,
        use_flip=True,
        coco_unique_tags=False,
    ):
        self.data_dir = Path(data_dir)
        self.feat_dir = (
            Path(feat_dir) if feat_dir is not None and str(feat_dir) else None
        )
        self.json_dir = (
            Path(json_dir) if json_dir is not None and str(json_dir) else self.data_dir
        )
        self.split = split
        self.max_slots = max_slots
        self.use_flip = use_flip and (split == "train")
        self.coco_unique_tags = coco_unique_tags

        feat_dir = self.feat_dir or (self.data_dir / "preprocessed_features")

        with open(_resolve_split_json(self.json_dir, split)) as f:
            raw_data = json.load(f)

        text_feat_path = feat_dir / "text_features" / f"{split}_text_features.pt"
        text_data = load_tensor_mmap(text_feat_path, weights_only=False)
        self.event_to_idx = {}
        for i, eid in enumerate(text_data["event_ids"]):
            self.event_to_idx[eid] = i
        # Prefer semantic_features, fall back to simple_semantic_features (COCO only has simple)
        if "semantic_features" in text_data:
            self._sem_features = text_data["semantic_features"]
        else:
            self._sem_features = text_data["simple_semantic_features"]
        self._annotation_features = (
            text_data["annotation_features"]
            if "annotation_features" in text_data
            else self._sem_features
        )
        self.embed_dim = self._sem_features.shape[-1]

        scene_feat_path = feat_dir / "text_features" / f"{split}_scene_features.pt"
        self._scene_features = None
        self.scene_clip_to_idx = {}
        if scene_feat_path.exists():
            scene_data = load_tensor_mmap(scene_feat_path, weights_only=False)
            for i, cid in enumerate(scene_data["clip_ids"]):
                self.scene_clip_to_idx[cid] = i
            self._scene_features = scene_data["scene_features"]

        vis_feat_dir = feat_dir / "siglip2_trunk_features"
        self.vis_batch_files = sorted(vis_feat_dir.glob("feat_batch_*.pt"))
        cache_path = vis_feat_dir / "path_to_loc_index.pt"
        self.path_to_loc = build_or_load_path_index(self.vis_batch_files, cache_path)

        if self.use_flip:
            flip_feat_dir = feat_dir / "siglip2_trunk_features_flip"
            self.flip_batch_files = sorted(flip_feat_dir.glob("feat_batch_*.pt"))
            flip_cache = flip_feat_dir / "path_to_loc_index.pt"
            self.flip_path_to_loc = build_or_load_path_index(
                self.flip_batch_files, flip_cache
            )
        else:
            self.flip_batch_files = []
            self.flip_path_to_loc = {}

        self.clips = []
        skipped = 0
        for clip in raw_data:
            clip_id = clip["clip_id"]
            image_path_str = clip.get("video_path") or clip.get("image_path", "")
            if not image_path_str:
                skipped += 1
                continue

            if clip_id.startswith("coco_"):
                coco_split = clip_id.split("_")[1]
                img_full_path = str(
                    self.data_dir / f"{coco_split}2017" / image_path_str
                )
            else:
                img_full_path = str(
                    _resolve_data_path(self.data_dir, image_path_str, "Image")
                )
            if img_full_path not in self.path_to_loc:
                skipped += 1
                continue
            img_loc = self.path_to_loc[img_full_path]
            flip_loc = (
                self.flip_path_to_loc.get(img_full_path) if self.use_flip else None
            )

            is_coco = clip.get("dist_reliable") is False or clip_id.startswith("coco_")
            dist_reliable_clip = not is_coco

            visual_events = []
            seen_tags = set()
            has_dup_tag = False
            for ev in clip.get("events", []):
                if ev.get("modality", "") not in ("visual_only", "audio_visual"):
                    continue
                eid = ev["event_id"]
                if eid not in self.event_to_idx:
                    continue
                tag = ev.get("semantic_tag", "")
                if is_coco and self.coco_unique_tags and tag in seen_tags:
                    has_dup_tag = True
                    break
                seen_tags.add(tag)
                azi = ev.get("azimuth", 0.0)
                elev = ev.get("elevation", 0.0)
                dist_m = (
                    UNRELIABLE_DIST_METERS
                    if is_coco
                    else ev.get("distance_meters", 5.0)
                )
                visual_events.append(
                    {
                        "event_id": eid,
                        "semantic_tag": tag,
                        "azi_class": azimuth_to_class(azi),
                        "elev_class": elevation_to_class(elev),
                        "dist_class": vis_distance_to_class(dist_m),
                        "azimuth": azi,
                        "bbox": ev.get("bbox"),
                    }
                )

            if has_dup_tag or len(visual_events) == 0:
                skipped += 1
                continue
            self.clips.append(
                {
                    "clip_id": clip_id,
                    "image_path": img_full_path,
                    "scene_text": clip.get("scene_description", ""),
                    "img_loc": img_loc,
                    "flip_loc": flip_loc,
                    "events": visual_events,
                    "dist_reliable": dist_reliable_clip,
                    "width": clip.get("width", 1),
                    "height": clip.get("height", 1),
                }
            )

        self._cached_batch_idx = None
        self._cached_features = None
        self._cached_batch_idx_flip = None
        self._cached_features_flip = None
        if self.max_slots is None:
            self.max_slots = max(
                [len(c["events"]) for c in self.clips],
                default=1,
            )
        print(
            f"Data2SampleVisualDataset [{split}]: {len(self.clips)} clips, "
            f"skipped {skipped}, max_slots={self.max_slots}"
        )

    def _load_img_batch(self, batch_idx):
        if batch_idx != self._cached_batch_idx:
            self._cached_features = load_tensor_mmap(
                self.vis_batch_files[batch_idx], weights_only=False
            )["t1"].float()
            self._cached_batch_idx = batch_idx
        return self._cached_features

    def _load_img_batch_flip(self, batch_idx):
        if batch_idx != self._cached_batch_idx_flip:
            self._cached_features_flip = load_tensor_mmap(
                self.flip_batch_files[batch_idx], weights_only=False
            )["t1"].float()
            self._cached_batch_idx_flip = batch_idx
        return self._cached_features_flip

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        clip = self.clips[idx]
        events = clip["events"]
        do_flip = (
            self.use_flip and clip["flip_loc"] is not None and random.random() < 0.5
        )

        if do_flip:
            vis_feat = self._load_img_batch_flip(clip["flip_loc"][0])[
                clip["flip_loc"][1]
            ]
        else:
            vis_feat = self._load_img_batch(clip["img_loc"][0])[clip["img_loc"][1]]

        n_events = min(len(events), self.max_slots)
        text_embs = torch.zeros(self.max_slots, self.embed_dim)
        annotation_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        source_mask = torch.zeros(self.max_slots, dtype=torch.bool)
        azi_labels = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels = torch.zeros(self.max_slots, dtype=torch.long)
        center_azi_labels = torch.zeros(self.max_slots, dtype=torch.long)
        center_elev_labels = torch.zeros(self.max_slots, dtype=torch.long)
        semantic_tags = [""] * self.max_slots

        for i in range(n_events):
            ev = events[i]
            feat_idx = self.event_to_idx[ev["event_id"]]
            text_embs[i] = self._sem_features[feat_idx]
            annotation_text_embs[i] = self._annotation_features[feat_idx]
            source_mask[i] = True
            semantic_tags[i] = ev.get("semantic_tag", "")
            azi_labels[i] = (
                flip_azimuth_class(ev["azi_class"]) if do_flip else ev["azi_class"]
            )
            elev_labels[i] = ev["elev_class"]
            dist_labels[i] = ev["dist_class"]
            if ev.get("bbox") is not None:
                center_azi, center_elev = _bbox_center_to_angles(
                    ev["bbox"], clip.get("width", 1), clip.get("height", 1)
                )
                if do_flip:
                    center_azi = -center_azi
                center_azi_labels[i] = azimuth_to_class(center_azi)
                center_elev_labels[i] = elevation_to_class(center_elev)

        has_scene = clip["clip_id"] in self.scene_clip_to_idx
        scene_feat = (
            self._scene_features[self.scene_clip_to_idx[clip["clip_id"]]]
            if has_scene
            else torch.zeros(self.embed_dim)
        )

        return {
            "clip_id": clip["clip_id"],
            "image_path": clip.get("image_path", ""),
            "scene_text": clip.get("scene_text", ""),
            "vis_features": vis_feat,
            "text_embs": text_embs,
            "annotation_text_embs": annotation_text_embs,
            "source_mask": source_mask,
            "azi_labels": azi_labels,
            "elev_labels": elev_labels,
            "dist_labels": dist_labels,
            "center_azi_labels": center_azi_labels,
            "center_elev_labels": center_elev_labels,
            "semantic_tags": semantic_tags,
            "n_events": torch.tensor(n_events),
            "scene_feat": scene_feat,
            "has_scene": has_scene,
            "is_flipped": do_flip,
            "dist_reliable": clip.get("dist_reliable", True),
        }


def visual_collate_fn(batch):
    return {
        "clip_ids": [s["clip_id"] for s in batch],
        "image_paths": [s.get("image_path", "") for s in batch],
        "scene_texts": [s.get("scene_text", "") for s in batch],
        "vis_features": torch.stack([s["vis_features"] for s in batch]),
        "text_embs": torch.stack([s["text_embs"] for s in batch]),
        "annotation_text_embs": torch.stack([s["annotation_text_embs"] for s in batch]),
        "source_mask": torch.stack([s["source_mask"] for s in batch]),
        "azi_labels": torch.stack([s["azi_labels"] for s in batch]),
        "elev_labels": torch.stack([s["elev_labels"] for s in batch]),
        "dist_labels": torch.stack([s["dist_labels"] for s in batch]),
        "center_azi_labels": torch.stack([s["center_azi_labels"] for s in batch]),
        "center_elev_labels": torch.stack([s["center_elev_labels"] for s in batch]),
        "semantic_tags": [s["semantic_tags"] for s in batch],
        "n_events": torch.stack([s["n_events"] for s in batch]),
        "scene_feat": torch.stack([s["scene_feat"] for s in batch]),
        "has_scene": torch.tensor([s["has_scene"] for s in batch]),
        "is_flipped": torch.tensor([s["is_flipped"] for s in batch]),
        "dist_reliable": torch.tensor([s["dist_reliable"] for s in batch]),
    }
