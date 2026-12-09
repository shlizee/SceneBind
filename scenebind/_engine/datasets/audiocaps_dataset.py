#!/usr/bin/env python3
"""AudioCaps-style cached dataset with optional one-caption-per-audio epoch sampling."""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .audio_utils import build_or_load_path_index, load_audio_clip, load_tensor_mmap


class AudioCapsCachedDataset(Dataset):
    def __init__(
        self,
        cache_path,
        audio_cache_path=None,
        sample_rate=16000,
        audio_length=10,
        deduplicate=False,
        unique_audio_per_epoch=False,
        is_train=False,
        seed=42,
    ):
        self.sample_rate = sample_rate
        self.target_samples = sample_rate * audio_length
        self.unique_audio_per_epoch = unique_audio_per_epoch
        self.is_train = is_train
        self.seed = seed
        cache = load_tensor_mmap(cache_path, weights_only=False)
        self.caption_embs = cache["caption_embs"]
        self.event_embs = cache["event_embs"]
        self.event_mask = cache["event_mask"]
        self.n_events = cache["n_events"]
        self.samples = cache["samples"]
        self.embed_dim = cache["embed_dim"]
        self.max_events = cache["max_events"]
        self.audio_features = None
        self.audio_feature_dim = None
        self.audio_num_frames = None
        self.audio_batch_files = []
        self.audio_path_to_loc = {}
        self._cached_audio_batch_idx = None
        self._cached_audio_batch = None
        self.audio_cache_source = str(audio_cache_path) if audio_cache_path else None
        self.audio_cache_hit_count = 0
        self.audio_cache_miss_count = 0
        self.audio_cache_miss_examples = []
        self.audio_cache_basename_match_miss_count = 0
        self.audio_cache_basename_match_examples = []
        if audio_cache_path:
            audio_cache_path = Path(audio_cache_path)
            if not audio_cache_path.exists():
                audio_cache_path = None
            elif audio_cache_path.is_dir():
                self.audio_batch_files = sorted(audio_cache_path.glob("feat_batch_*.pt"))
                if not self.audio_batch_files:
                    raise FileNotFoundError(
                        f"No feat_batch_*.pt files found in {audio_cache_path}"
                    )
                index_path = audio_cache_path / "path_to_loc_index.pt"
                self.audio_path_to_loc = build_or_load_path_index(
                    self.audio_batch_files, index_path
                )
                first_batch = load_tensor_mmap(
                    self.audio_batch_files[0], weights_only=False
                )["audio_features"]
                self.audio_num_frames = int(first_batch.shape[1])
                self.audio_feature_dim = int(first_batch.shape[2])
            elif audio_cache_path is not None:
                audio_cache = load_tensor_mmap(audio_cache_path, weights_only=False)
                self.audio_features = audio_cache["audio_features"]
                if int(self.audio_features.shape[0]) != len(self.samples):
                    raise ValueError(
                        f"Audio cache size mismatch for {audio_cache_path}: "
                        f"{int(self.audio_features.shape[0])} features vs {len(self.samples)} samples"
                    )
                self.audio_num_frames = int(self.audio_features.shape[1])
                self.audio_feature_dim = int(self.audio_features.shape[2])
        self._audio_groups = []
        self._active_indices = None
        if deduplicate:
            seen = set()
            keep = []
            for i, s in enumerate(self.samples):
                key = s.get(
                    "audio_path", f"{s.get('youtube_id')}_{s.get('start_time')}"
                )
                if key not in seen:
                    seen.add(key)
                    keep.append(i)
            self.caption_embs = self.caption_embs[keep]
            self.event_embs = self.event_embs[keep]
            self.event_mask = self.event_mask[keep]
            self.n_events = self.n_events[keep]
            self.samples = [self.samples[i] for i in keep]
        if self.unique_audio_per_epoch:
            self._build_audio_groups()
            self.set_epoch(0)
        self._build_audio_cache_summary()

    def __len__(self):
        if self._active_indices is not None:
            return len(self._active_indices)
        return len(self.samples)

    @staticmethod
    def _sample_audio_key(sample):
        return sample.get("audio_path") or f"{sample.get('youtube_id')}_{sample.get('start_time')}"

    def _build_audio_groups(self):
        groups = {}
        for idx, sample in enumerate(self.samples):
            groups.setdefault(self._sample_audio_key(sample), []).append(idx)
        self._audio_groups = list(groups.values())

    def set_epoch(self, epoch):
        if not self.unique_audio_per_epoch:
            return
        rng = random.Random(self.seed + int(epoch))
        self._active_indices = [rng.choice(group) for group in self._audio_groups]
        rng.shuffle(self._active_indices)

    def _resolve_index(self, idx):
        if self._active_indices is not None:
            return self._active_indices[idx]
        return idx

    def _audio_cache_debug_meta(self, raw_idx):
        sample = self.samples[raw_idx]
        audio_key = sample.get("audio_path") or self._sample_audio_key(sample)
        if self.audio_batch_files:
            if audio_key in self.audio_path_to_loc:
                batch_idx, idx_in_batch = self.audio_path_to_loc[audio_key]
                return {
                    "audio_path": audio_key,
                    "audio_cache_batch": str(self.audio_batch_files[batch_idx]),
                    "audio_cache_index": int(idx_in_batch),
                    "audio_cache_status": "cache_hit",
                }
            return {
                "audio_path": audio_key,
                "audio_cache_batch": "raw_audio_fallback",
                "audio_cache_status": "path_not_in_index",
            }
        if self.audio_features is not None:
            return {
                "audio_path": audio_key,
                "audio_cache_batch": "full_tensor",
                "audio_cache_index": int(raw_idx),
                "audio_cache_status": "cache_hit_full_tensor",
            }
        return {
            "audio_path": audio_key,
            "audio_cache_batch": "raw_audio_fallback",
            "audio_cache_status": (
                "no_audio_cache_batches"
                if self.audio_cache_source
                else "no_audio_cache_configured"
            ),
        }

    def _build_audio_cache_summary(self):
        hit_count = 0
        miss_count = 0
        miss_examples = []
        basename_match_miss_count = 0
        basename_match_examples = []
        cache_paths_by_name = defaultdict(list)
        for key in self.audio_path_to_loc.keys():
            cache_paths_by_name[Path(str(key)).name].append(str(key))
        for raw_idx in range(len(self.samples)):
            meta = self._audio_cache_debug_meta(raw_idx)
            if str(meta["audio_cache_status"]).startswith("cache_hit"):
                hit_count += 1
            else:
                miss_count += 1
                if len(miss_examples) < 5:
                    miss_examples.append(
                        f"{meta['audio_path']} ({meta['audio_cache_status']})"
                    )
                basename = Path(str(meta["audio_path"])).name
                if basename in cache_paths_by_name:
                    basename_match_miss_count += 1
                    if len(basename_match_examples) < 5:
                        basename_match_examples.append(
                            f"{meta['audio_path']} -> {cache_paths_by_name[basename][0]}"
                        )
        self.audio_cache_hit_count = hit_count
        self.audio_cache_miss_count = miss_count
        self.audio_cache_miss_examples = miss_examples
        self.audio_cache_basename_match_miss_count = basename_match_miss_count
        self.audio_cache_basename_match_examples = basename_match_examples

    def audio_cache_summary(self):
        return {
            "source": self.audio_cache_source,
            "hits": int(self.audio_cache_hit_count),
            "misses": int(self.audio_cache_miss_count),
            "miss_examples": list(self.audio_cache_miss_examples),
            "basename_match_misses": int(self.audio_cache_basename_match_miss_count),
            "basename_match_examples": list(self.audio_cache_basename_match_examples),
            "n_samples": len(self.samples),
        }

    def get_text_item(self, idx):
        raw_idx = self._resolve_index(idx)
        s = self.samples[raw_idx]
        return {
            "caption_emb": self.caption_embs[raw_idx],
            "event_emb": self.event_embs[raw_idx],
            "event_mask": self.event_mask[raw_idx],
            "n_events": self.n_events[raw_idx],
            "audio_key": self._sample_audio_key(s),
        }

    def _load_audio(self, audio_path):
        return load_audio_clip(
            audio_path,
            target_sr=self.sample_rate,
            target_samples=self.target_samples,
            random_crop=self.is_train,
            stage_prefix="audiocaps_load_audio",
            out_channels=2,
        )

    def _get_audio_item(self, raw_idx):
        sample = self.samples[raw_idx]
        meta = self._audio_cache_debug_meta(raw_idx)
        audio_key = meta["audio_path"]
        if str(meta["audio_cache_status"]).startswith("cache_hit"):
            if meta["audio_cache_status"] == "cache_hit":
                batch_idx = self.audio_batch_files.index(Path(meta["audio_cache_batch"]))
                idx_in_batch = int(meta["audio_cache_index"])
                if batch_idx != self._cached_audio_batch_idx:
                    self._cached_audio_batch = load_tensor_mmap(
                        self.audio_batch_files[batch_idx], weights_only=False
                    )["audio_features"]
                    self._cached_audio_batch_idx = batch_idx
                return {"audio_m2d": self._cached_audio_batch[idx_in_batch]}
            return {"audio_m2d": self.audio_features[raw_idx]}
        return {"audio_wav": self._load_audio(sample["audio_path"])}

    def __getitem__(self, idx):
        raw_idx = self._resolve_index(idx)
        s = self.samples[raw_idx]
        item = {
            "index": raw_idx,
            "caption_emb": self.caption_embs[raw_idx],
            "event_emb": self.event_embs[raw_idx],
            "event_mask": self.event_mask[raw_idx],
            "n_events": self.n_events[raw_idx],
            "audio_key": self._sample_audio_key(s),
        }
        item.update(self._get_audio_item(raw_idx))
        return item


def audiocaps_collate_fn(batch):
    max_events = max(int(b["event_emb"].shape[0]) for b in batch)

    padded_event_embs = []
    padded_event_masks = []
    for b in batch:
        n_events = int(b["event_emb"].shape[0])
        pad_events = max_events - n_events
        if pad_events > 0:
            padded_event_embs.append(
                F.pad(b["event_emb"], (0, 0, 0, pad_events))
            )
            padded_event_masks.append(F.pad(b["event_mask"], (0, pad_events)))
        else:
            padded_event_embs.append(b["event_emb"])
            padded_event_masks.append(b["event_mask"])

    collated = {
        "indices": torch.tensor([b["index"] for b in batch], dtype=torch.long),
        "caption_emb": torch.stack([b["caption_emb"] for b in batch]),
        "event_emb": torch.stack(padded_event_embs),
        "event_mask": torch.stack(padded_event_masks),
        "n_events": torch.stack([b["n_events"] for b in batch]),
    }
    if "audio_m2d" in batch[0]:
        collated["audio_m2d"] = torch.stack([b["audio_m2d"] for b in batch])
    else:
        collated["audio_wav"] = torch.stack([b["audio_wav"] for b in batch])
    return collated
