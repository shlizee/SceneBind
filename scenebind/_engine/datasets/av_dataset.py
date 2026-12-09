#!/usr/bin/env python3
"""
Cross-modal Audio-Visual paired dataset for finetuning.

Loads paired audio + visual features for the same clip from data_2sample.
Only clips with audio_visual events (both modalities) are included.

Each sample provides both audio waveform and pre-cached SigLIP2 visual
trunk features, plus per-event GT with unified spatial labels:
  - azi: 14 classes (audio bin system)
  - elev: 5 classes (audio bin system)
  - dist: 4 classes (visual bin system)
"""

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .audio_utils import _load_and_pad_audio, build_or_load_path_index, load_tensor_mmap
from .spatial_bins import remap_azi_to_detr, remap_elev_to_detr, vis_distance_to_class


_BINAURAL_FILTER_ENV = "BINAURAL_FILTER"
_BINAURAL_IGNORE_REPEAT_OVERLAP_ENV = "BINAURAL_IGNORE_REPEAT_OVERLAP"
_TEST_VIDEO_SUBSET_ENV = "BINAURAL_TEST_ONE_PER_VIDEO"
_TEST_VIDEO_SUBSET_DEFAULT = "1"
_TEST_VIDEO_SUBSET_VERSION = "v6"
_TEST_VIDEO_SUBSET_SEED = 0
_TEST_MAX_CLIPS_PER_VIDEO = 4
_TEST_MAX_CLUSTER_OVERLAP = 1.0
_TEST_EXTRA_CLIP_MIN_GAIN = 5.0
_TEST_MAX_CLIPS_PER_CHANNEL = 20


def _subset_file_name(split):
    return f"{split}_one_per_video_direction_cluster_clip_ids.txt"


def _resolve_split_json(
    json_root: Path, split: str, feat_root: Path | None = None
) -> Path:
    """Resolve a split JSON from the raw dataset root or preprocessed feature root."""
    split_path = Path(split)
    if split_path.suffix == ".json" and split_path.exists():
        return split_path
    direct = json_root / f"{split}.json"
    if direct.exists():
        return direct
    if feat_root is not None:
        feat_direct = Path(feat_root) / f"{split}.json"
        if feat_direct.exists():
            return feat_direct
    return direct


def _resolve_sphere_split_json(data_root: Path, split: str, feat_root: Path | None = None) -> Path:
    """Resolve sphere360 split JSON under dataset root, pipeline/, or feature root."""
    split_path = Path(split)
    if split_path.suffix == ".json" and split_path.exists():
        return split_path
    direct = data_root / f"{split}.json"
    if direct.exists():
        return direct
    pipeline = data_root / "pipeline" / f"{split}.json"
    if pipeline.exists():
        return pipeline
    if feat_root is not None:
        feat_direct = Path(feat_root) / f"{split}.json"
        if feat_direct.exists():
            return feat_direct
    if split == "test":
        for name in (
            "test_confirmed_augmentation_0425.json",
            "test_confirmed_0425.json",
        ):
            candidate = data_root / name
            if candidate.exists():
                return candidate
        candidates = sorted(
            data_root.glob("test*augmentation*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return direct


def _resolve_split_feature_file(text_dir: Path, split: str, suffix: str) -> Path:
    """Resolve {split}_{suffix}, with a test-split fallback for dated caches."""
    text_dir = Path(text_dir)
    direct = text_dir / f"{split}_{suffix}"
    if direct.exists():
        return direct
    if split.startswith("test_"):
        base = text_dir / f"test_{suffix}"
        if base.exists():
            return base
    if split == "test":
        candidates = sorted(
            text_dir.glob(f"{split}_*_{suffix}"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return direct


def _repeat_overlap_ignore_file(split):
    # SceneBind release change: keep private cohort lists outside the code package.
    default = Path(__file__).resolve().parent / "binaural_filters"
    directory = Path(os.environ.get("SCENEBIND_BINAURAL_FILTER_DIR", default))
    return directory / f"{split}_cluster_spatial_modality_clip_ids.txt"


def _subset_header(split):
    return (
        f"# {_TEST_VIDEO_SUBSET_VERSION} balanced one-clip-per-video subset "
        f"for binaural {split} split\n"
        "# policy: one randomized greedy choice per video, balanced over direction and cluster_id\n"
    )


def _safe_mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def _event_sem_key(ev):
    return (
        ev.get("semantic_tag")
        or ev.get("object")
        or ev.get("semantic_anno")
        or ev.get("event_id")
        or ""
    )


def _event_spatial_key(ev):
    return (
        int(ev.get("azimuth", 0)),
        int(ev.get("elevation", 0)),
        str(ev.get("distance", "")),
    )


def _event_direction_key(ev):
    direction = str(ev.get("direction", "") or "").strip().lower()
    if direction:
        return direction
    try:
        azi = float(ev.get("azimuth", 0))
    except (TypeError, ValueError):
        return "unknown"
    if azi <= -45.0:
        return "left"
    if azi >= 45.0:
        return "right"
    if abs(azi) <= 20.0:
        return "front"
    return "slight"


def _is_front_event(ev):
    direction = str(ev.get("direction", "")).lower()
    if direction == "front":
        return True
    try:
        azi = float(ev.get("azimuth", 0))
    except (TypeError, ValueError):
        azi = 0.0
    return abs(azi) <= 20.0


def _is_sphere_front_event(ev, max_abs_azi=90.0):
    try:
        azi = float(ev.get("azimuth", 0))
    except (TypeError, ValueError):
        return False
    return abs(azi) <= float(max_abs_azi)


def _is_sphere_elev_event(ev, min_elev=None, max_elev=None):
    if min_elev is None and max_elev is None:
        return True
    try:
        elev = float(ev.get("elevation", 0))
    except (TypeError, ValueError):
        return False
    if min_elev is not None and elev < float(min_elev):
        return False
    if max_elev is not None and elev > float(max_elev):
        return False
    return True


def _valid_av_events(clip, event_to_idx):
    valid = []
    for ev in clip.get("events", []):
        if ev.get("modality") != "audio_visual":
            continue
        eid = ev.get("event_id")
        if eid in event_to_idx:
            valid.append(ev)
    return valid


def _valid_scored_events(clip, event_to_idx):
    valid = []
    for ev in clip.get("events", []):
        if ev.get("modality") not in {"audio_visual", "audio_only", "visual_only"}:
            continue
        eid = ev.get("event_id")
        if eid in event_to_idx:
            valid.append(ev)
    return valid


def _valid_front_balance_events(clip, event_to_idx):
    valid = []
    for ev in clip.get("events", []):
        if ev.get("modality") not in {"audio_visual", "audio_only", "visual_only"}:
            continue
        eid = ev.get("event_id")
        if eid in event_to_idx:
            valid.append(ev)
    return valid


def _candidate_stats(clip, event_to_idx):
    av_events = _valid_av_events(clip, event_to_idx)
    scored_events = _valid_scored_events(clip, event_to_idx)
    front_balance_events = _valid_front_balance_events(clip, event_to_idx)
    sem_keys = {_event_sem_key(ev) for ev in scored_events if _event_sem_key(ev)}
    spa_keys = {_event_spatial_key(ev) for ev in scored_events}
    cluster_keys = {
        ev.get("cluster_id")
        for ev in scored_events
        if ev.get("cluster_id") is not None
    }
    direction_keys = {_event_direction_key(ev) for ev in scored_events}
    vi_scores = [ev.get("sim_im_vi_t") for ev in scored_events]
    at_scores = [ev.get("sim_clap_a_t") for ev in scored_events]
    modality_counter = Counter(ev.get("modality", "") for ev in scored_events)
    return {
        "clip": clip,
        "clip_id": clip.get("clip_id", ""),
        "video_id": clip.get("video_id", ""),
        "channel_id": clip.get("channel_id", ""),
        "av_events": av_events,
        "scored_events": scored_events,
        "av_count": len(av_events),
        "total_count": len(scored_events),
        "audio_only_count": modality_counter["audio_only"],
        "visual_only_count": modality_counter["visual_only"],
        "front_balance_count": len(front_balance_events),
        "front_count": sum(1 for ev in front_balance_events if _is_front_event(ev)),
        "sem_keys": sem_keys,
        "spa_keys": spa_keys,
        "cluster_keys": cluster_keys,
        "direction_keys": direction_keys,
        "avg_vi_score": _safe_mean(vi_scores),
        "avg_at_score": _safe_mean(at_scores),
        "scene_len": len((clip.get("scene_description") or "").split()),
    }


def _candidate_base_score(stats):
    return (
        0.75 * stats["av_count"]
        - 0.5 * _object_clutter_penalty(stats)
    )


def _object_clutter_penalty(stats):
    extra_objects = max(stats["total_count"] - stats["av_count"], 0)
    total_overflow = max(stats["total_count"] - 3, 0)
    visual_only_overflow = max(stats["visual_only_count"] - 1, 0)
    return (
        0.35 * total_overflow
        + 0.75 * extra_objects
        + 1.25 * visual_only_overflow
    )


def _candidate_diversity_bonus(stats, sem_counter, spa_counter):
    bonus = 0.0
    for key in stats["sem_keys"]:
        bonus += 1.0 / (1.0 + sem_counter[key])
    for key in stats["spa_keys"]:
        bonus += 1.0 / (1.0 + spa_counter[key])
    return bonus


def _unseen_spatial_gain(stats, spa_counter):
    return sum(1.0 for key in stats["spa_keys"] if spa_counter[key] == 0)


def _unseen_semantic_gain(stats, sem_counter):
    return sum(1.0 for key in stats["sem_keys"] if sem_counter[key] == 0)


def _counter_balance_bonus(keys, counter):
    if not keys:
        return 0.0
    counts = [counter[k] for k in keys]
    mean_count = sum(counts) / len(counts)
    return sum((mean_count - c) for c in counts)


def _counter_balance_penalty(keys, counter):
    if not keys:
        return 0.0
    counts = [counter[k] for k in keys]
    if not counts:
        return 0.0
    mean_count = sum(counter.values()) / max(len(counter), 1) if counter else 0.0
    return sum(max(c - mean_count, 0.0) for c in counts)


def _spatial_balance_bonus(stats, spa_counter):
    return _counter_balance_bonus(stats["spa_keys"], spa_counter)


def _semantic_balance_bonus(stats, sem_counter):
    return _counter_balance_bonus(stats["sem_keys"], sem_counter)


def _spatial_balance_penalty(stats, spa_counter):
    return _counter_balance_penalty(stats["spa_keys"], spa_counter)


def _semantic_balance_penalty(stats, sem_counter):
    return _counter_balance_penalty(stats["sem_keys"], sem_counter)


def _channel_bonus(stats, channel_counter):
    channel_id = stats["channel_id"]
    if not channel_id:
        return 0.0
    return 1.0 / (1.0 + channel_counter[channel_id])


def _channel_penalty(stats, channel_counter):
    channel_id = stats["channel_id"]
    if not channel_id:
        return 0.0
    count = channel_counter[channel_id]
    return float(count * count)


def _video_cluster_overlap(stats, selected_cluster_keys):
    if not stats["cluster_keys"] or not selected_cluster_keys:
        return 0.0
    inter = len(stats["cluster_keys"] & selected_cluster_keys)
    union = len(stats["cluster_keys"] | selected_cluster_keys)
    return inter / max(union, 1)


def _video_novelty_bonus(stats, selected_cluster_keys):
    if not stats["cluster_keys"]:
        return 0.0
    novel = len(stats["cluster_keys"] - selected_cluster_keys)
    return novel / max(len(stats["cluster_keys"]), 1)


def _front_heavy_penalty(stats, front_counter):
    if stats["front_balance_count"] <= 0:
        return 0.0
    front_ratio = stats["front_count"] / max(stats["front_balance_count"], 1)
    selected_front_ratio = front_counter["front"] / max(
        front_counter["front"] + front_counter["nonfront"], 1
    )
    return front_ratio * (1.0 + 2.0 * selected_front_ratio)


def _front_balance_bonus(stats, front_counter):
    if stats["front_balance_count"] <= 0:
        return 0.0
    nonfront_ratio = (stats["front_balance_count"] - stats["front_count"]) / max(
        stats["front_balance_count"], 1
    )
    selected_front_ratio = front_counter["front"] / max(
        front_counter["front"] + front_counter["nonfront"], 1
    )
    return nonfront_ratio * (0.5 + selected_front_ratio)


def _build_balanced_test_subset(raw_data, event_to_idx):
    groups = defaultdict(list)
    for clip in raw_data:
        video_id = clip.get("video_id") or clip.get("clip_id")
        groups[video_id].append(_candidate_stats(clip, event_to_idx))

    # Pick groups with richer candidates first so diversity-sensitive choices are made early,
    # while the per-video candidate choice still has seeded random tie-breaking.
    ordered_video_ids = sorted(
        groups,
        key=lambda vid: (
            len({key for s in groups[vid] for key in s["direction_keys"]}),
            len({key for s in groups[vid] for key in s["cluster_keys"]}),
            max(len(s["spa_keys"]) for s in groups[vid]),
            max(_candidate_base_score(s) for s in groups[vid]),
            max(s["av_count"] for s in groups[vid]),
            vid,
        ),
        reverse=True,
    )

    rng = random.Random(_TEST_VIDEO_SUBSET_SEED)
    selected = []
    direction_counter = Counter()
    cluster_counter = Counter()
    sem_counter = Counter()
    spa_counter = Counter()
    channel_counter = Counter()

    def _commit(stats):
        selected.append(stats["clip_id"])
        if stats["channel_id"]:
            channel_counter[stats["channel_id"]] += 1
        for key in stats["direction_keys"]:
            direction_counter[key] += 1
        for key in stats["cluster_keys"]:
            cluster_counter[key] += 1
        for key in stats["sem_keys"]:
            sem_counter[key] += 1
        for key in stats["spa_keys"]:
            spa_counter[key] += 1

    def _rarity_bonus(keys, counter):
        return sum(1.0 / (1.0 + counter[key]) for key in keys)

    def _seen_penalty(keys, counter):
        return sum(counter[key] for key in keys)

    for video_id in ordered_video_ids:
        candidates = list(groups[video_id])
        rng.shuffle(candidates)
        best = max(
            candidates,
            key=lambda s: (
                _candidate_base_score(s)
                + 6.0 * _rarity_bonus(s["direction_keys"], direction_counter)
                + 4.0 * _rarity_bonus(s["cluster_keys"], cluster_counter)
                + 2.0 * _unseen_spatial_gain(s, spa_counter)
                + 1.0 * _unseen_semantic_gain(s, sem_counter)
                - 1.5 * _seen_penalty(s["direction_keys"], direction_counter)
                - 1.0 * _seen_penalty(s["cluster_keys"], cluster_counter)
                + 0.25 * _channel_bonus(s, channel_counter)
                - 2.0 * _channel_penalty(s, channel_counter)
                - 0.5 * _object_clutter_penalty(s),
                _rarity_bonus(s["direction_keys"], direction_counter),
                _rarity_bonus(s["cluster_keys"], cluster_counter),
                s["av_count"],
                len(s["direction_keys"]),
                len(s["cluster_keys"]),
                len(s["spa_keys"]),
                len(s["sem_keys"]),
                rng.random(),
            ),
        )
        _commit(best)

    return selected


def _filter_selected_one_per_video(raw_data, selected):
    selected = set(selected)
    filtered = []
    seen_clip_ids = set()
    seen_video_ids = set()
    for clip in raw_data:
        clip_id = clip.get("clip_id")
        if clip_id not in selected or clip_id in seen_clip_ids:
            continue
        video_id = clip.get("video_id") or clip_id
        if video_id in seen_video_ids:
            continue
        filtered.append(clip)
        seen_clip_ids.add(clip_id)
        seen_video_ids.add(video_id)
    return filtered


def _load_or_build_test_subset(raw_data, subset_path, event_to_idx, split):
    if subset_path.exists():
        selected = {
            line.strip()
            for line in subset_path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        filtered = _filter_selected_one_per_video(raw_data, selected)
        if filtered:
            print(
                f"Loaded persisted binaural test subset: {len(filtered)} / {len(raw_data)} clips "
                f"from {subset_path}"
            )
            return filtered

    chosen_clip_ids = _build_balanced_test_subset(raw_data, event_to_idx)
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    subset_path.write_text(_subset_header(split) + "\n".join(chosen_clip_ids) + "\n")
    filtered = _filter_selected_one_per_video(raw_data, chosen_clip_ids)
    print(
        f"Built persisted binaural test subset: {len(filtered)} / {len(raw_data)} clips "
        f"saved to {subset_path}"
    )
    return filtered


def _load_repeat_overlap_ignore_set(split):
    ignore_path = _repeat_overlap_ignore_file(split)
    if not ignore_path.exists():
        return set(), ignore_path
    ignore_ids = {
        line.strip()
        for line in ignore_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    return ignore_ids, ignore_path


def _summarize_test_subset(raw_data, selected_data, event_to_idx, split):
    def _summarize(clips):
        av_counts = []
        audio_only_counts = []
        visual_only_counts = []
        vi_scores = []
        at_scores = []
        sem_counter = Counter()
        spa_counter = Counter()
        direction_counter = Counter()
        cluster_counter = Counter()
        channel_counter = Counter()
        video_ids = set()
        video_counts = Counter()
        for clip in clips:
            video_id = clip.get("video_id") or clip.get("clip_id")
            video_ids.add(video_id)
            video_counts[video_id] += 1
            channel_id = clip.get("channel_id")
            if channel_id:
                channel_counter[channel_id] += 1
            av_events = _valid_av_events(clip, event_to_idx)
            scored_events = _valid_scored_events(clip, event_to_idx)
            av_counts.append(len(av_events))
            audio_only_counts.append(
                sum(1 for ev in scored_events if ev.get("modality") == "audio_only")
            )
            visual_only_counts.append(
                sum(1 for ev in scored_events if ev.get("modality") == "visual_only")
            )
            for ev in scored_events:
                if ev.get("sim_im_vi_t") is not None:
                    vi_scores.append(float(ev["sim_im_vi_t"]))
                if ev.get("sim_clap_a_t") is not None:
                    at_scores.append(float(ev["sim_clap_a_t"]))
                sem_key = _event_sem_key(ev)
                if sem_key:
                    sem_counter[sem_key] += 1
                spa_counter[_event_spatial_key(ev)] += 1
                direction_counter[_event_direction_key(ev)] += 1
                if ev.get("cluster_id") is not None:
                    cluster_counter[ev.get("cluster_id")] += 1

        n = len(clips)
        av_sorted = sorted(av_counts)
        return {
            "clips": n,
            "video_ids": len(video_ids),
            "channels": len(channel_counter),
            "avg_clips_per_video": (n / max(len(video_ids), 1)) if n else 0.0,
            "max_clips_per_video": max(video_counts.values()) if video_counts else 0,
            "total_av_events": sum(av_counts),
            "avg_av_per_clip": (sum(av_counts) / n) if n else 0.0,
            "median_av_per_clip": av_sorted[n // 2] if n else 0,
            "avg_a_per_clip": (sum(audio_only_counts) / n) if n else 0.0,
            "avg_v_per_clip": (sum(visual_only_counts) / n) if n else 0.0,
            "avg_sim_im_vi_t": _safe_mean(vi_scores),
            "avg_sim_clap_a_t": _safe_mean(at_scores),
            "unique_semantics": len(sem_counter),
            "unique_spatial_bins": len(spa_counter),
            "unique_directions": len(direction_counter),
            "unique_clusters": len(cluster_counter),
        }

    all_stats = _summarize(raw_data)
    sub_stats = _summarize(selected_data)
    if not sub_stats["clips"]:
        return

    print(f"[binaural {split} subset]")
    print(
        "  clips="
        f"{sub_stats['clips']}/{all_stats['clips']} ({100.0 * sub_stats['clips'] / max(all_stats['clips'], 1):.1f}%) "
        f"video_ids={sub_stats['video_ids']}/{all_stats['video_ids']} "
        f"channels={sub_stats['channels']}/{all_stats['channels']}"
    )
    print(
        "  clips_per_video="
        f"{sub_stats['avg_clips_per_video']:.2f} "
        f"(max={sub_stats['max_clips_per_video']}) "
        f"av_events="
        f"{sub_stats['total_av_events']}/{all_stats['total_av_events']} "
        f"({100.0 * sub_stats['total_av_events'] / max(all_stats['total_av_events'], 1):.1f}%) "
        f"avg_av_per_clip={sub_stats['avg_av_per_clip']:.2f} "
        f"(full={all_stats['avg_av_per_clip']:.2f}) "
        f"avg_a_per_clip={sub_stats['avg_a_per_clip']:.2f} "
        f"(full={all_stats['avg_a_per_clip']:.2f}) "
        f"avg_v_per_clip={sub_stats['avg_v_per_clip']:.2f} "
        f"(full={all_stats['avg_v_per_clip']:.2f}) "
        f"median={sub_stats['median_av_per_clip']}"
    )
    print(
        "  avg_sim_im_vi_t="
        f"{sub_stats['avg_sim_im_vi_t']:.4f} (full={all_stats['avg_sim_im_vi_t']:.4f}) "
        f"avg_sim_clap_a_t={sub_stats['avg_sim_clap_a_t']:.4f} "
        f"(full={all_stats['avg_sim_clap_a_t']:.4f})"
    )
    print(
        "  unique_semantics="
        f"{sub_stats['unique_semantics']}/{all_stats['unique_semantics']} "
        f"({100.0 * sub_stats['unique_semantics'] / max(all_stats['unique_semantics'], 1):.1f}%) "
        f"unique_spatial_bins={sub_stats['unique_spatial_bins']}/{all_stats['unique_spatial_bins']} "
        f"({100.0 * sub_stats['unique_spatial_bins'] / max(all_stats['unique_spatial_bins'], 1):.1f}%)"
    )
    print(
        "  unique_directions="
        f"{sub_stats['unique_directions']}/{all_stats['unique_directions']} "
        f"({100.0 * sub_stats['unique_directions'] / max(all_stats['unique_directions'], 1):.1f}%) "
        f"unique_clusters={sub_stats['unique_clusters']}/{all_stats['unique_clusters']} "
        f"({100.0 * sub_stats['unique_clusters'] / max(all_stats['unique_clusters'], 1):.1f}%)"
    )


class CrossModalAVDataset(Dataset):
    """Paired audio-visual dataset for cross-modal finetuning.

    Each sample provides:
      - audio_wav: [2, 320000] binaural audio (2s@48kHz -> 10s@32kHz padded)
      - vis_features: [256, 1152] pre-cached SigLIP2 visual trunk features
      - Shared GT: text_embs, source_mask
      - Unified spatial labels: azi_labels (14), elev_labels (5), dist_labels (4)
      - Only audio_visual events are used
    """

    def __init__(
        self,
        data_dir,
        feat_dir=None,
        json_dir=None,
        split="train",
        max_slots=50,
        use_flip=True,
        flip_prob=0.5,
        skip_media=False,
        load_visual_features=True,
        filter_binaural=None,
        allow_text_only_clips=False,
    ):
        self.data_dir = Path(data_dir)
        self.json_dir = (
            Path(json_dir) if json_dir is not None and str(json_dir) else self.data_dir
        )
        self.split = split
        self.max_slots = max_slots
        self.is_train = split == "train"
        self.use_flip = use_flip and self.is_train and not skip_media
        self.flip_prob = flip_prob
        self.skip_media = skip_media
        self.load_visual_features = load_visual_features
        self.allow_text_only_clips = allow_text_only_clips

        feat_dir = Path(feat_dir) if feat_dir is not None else (self.data_dir / "preprocessed_features")

        # --- Load JSON ---
        json_path = _resolve_split_json(self.json_dir, split, feat_dir)
        with open(json_path) as f:
            raw_data = json.load(f)

        ignore_repeat_overlap = (
            os.environ.get(_BINAURAL_IGNORE_REPEAT_OVERLAP_ENV, "1").lower()
            not in {"0", "false", "no"}
        )
        if (
            ignore_repeat_overlap
            and split in {"train", "val", "test"}
            and (self.data_dir.name == "binaural" or "SCENEBIND_BINAURAL_FILTER_DIR" in os.environ)
        ):
            ignore_clip_ids, ignore_path = _load_repeat_overlap_ignore_set(split)
            if ignore_clip_ids:
                before = len(raw_data)
                raw_data = [
                    clip
                    for clip in raw_data
                    if clip.get("clip_id") not in ignore_clip_ids
                ]
                print(
                    f"Applied repeat-overlap ignore list for binaural {split}: "
                    f"removed {before - len(raw_data)} / {before} clips from {ignore_path}"
                )
            else:
                print(
                    f"Repeat-overlap ignore list not found or empty for binaural {split}: "
                    f"{ignore_path}"
                )

        # --- Load text features (GT slot targets) ---
        text_feat_path = _resolve_split_feature_file(
            feat_dir / "text_features", split, "text_features.pt"
        )
        text_data = load_tensor_mmap(text_feat_path, weights_only=False)
        self.event_to_idx = {}
        for i, eid in enumerate(text_data["event_ids"]):
            self.event_to_idx[eid] = i
        self._sem_features = text_data["semantic_features"]
        self._simple_sem_features = (
            text_data["simple_semantic_features"]
            if "simple_semantic_features" in text_data
            else text_data["semantic_features"]
        )
        self._annotation_features = (
            text_data["annotation_features"]
            if "annotation_features" in text_data
            else self._sem_features
        )
        self._spatial_features = (
            text_data["spatial_features"]
            if "spatial_features" in text_data
            else self._annotation_features
        )
        self._hard_features = (
            text_data["hard_features"]
            if "hard_features" in text_data
            else self._spatial_features
        )
        self.embed_dim = self._sem_features.shape[-1]

        if filter_binaural is None:
            if split == "test":
                filter_binaural = (
                    os.environ.get(
                        _BINAURAL_FILTER_ENV,
                        os.environ.get(
                            _TEST_VIDEO_SUBSET_ENV, _TEST_VIDEO_SUBSET_DEFAULT
                        ),
                    ).lower()
                    not in {"0", "false", "no"}
                )
            else:
                filter_binaural = (
                    os.environ.get(_BINAURAL_FILTER_ENV, "0").lower()
                    not in {"0", "false", "no"}
                )
        use_subset = (
            split in {"train", "val", "test"}
            and self.data_dir.name == "binaural"
            and filter_binaural
        )
        if use_subset:
            subset_path = feat_dir / _subset_file_name(split)
            full_raw_data = raw_data
            raw_data = _load_or_build_test_subset(
                raw_data, subset_path, self.event_to_idx, split
            )
            _summarize_test_subset(full_raw_data, raw_data, self.event_to_idx, split)

        # --- Load scene features (scene_description encoding for clip-level A↔T/V↔T) ---
        scene_feat_path = _resolve_split_feature_file(
            feat_dir / "text_features", split, "scene_features.pt"
        )
        self._scene_features = None
        self.scene_clip_to_idx = {}
        if scene_feat_path.exists():
            scene_data = load_tensor_mmap(scene_feat_path, weights_only=False)
            for i, cid in enumerate(scene_data["clip_ids"]):
                self.scene_clip_to_idx[cid] = i
            self._scene_features = scene_data["scene_features"]

        # --- Build visual feature index ---
        vis_feat_dir = feat_dir / "siglip2_trunk_features"
        self.vis_batch_files = sorted(vis_feat_dir.glob("feat_batch_*.pt"))
        cache_path = vis_feat_dir / "path_to_loc_index.pt"
        self.path_to_loc = build_or_load_path_index(self.vis_batch_files, cache_path)

        # Flip features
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

        # --- Build clip list (only clips with BOTH audio and visual) ---
        self.clips = []
        skipped = 0
        for clip in raw_data:
            clip_id = clip["clip_id"]

            # Need audio path
            audio_path = clip.get("audio_path", "")
            if not audio_path:
                skipped += 1
                continue
            p = Path(audio_path)
            if p.is_absolute():
                full_audio = p
            elif p.parts and p.parts[0] == "Audio":
                full_audio = self.data_dir / p
            else:
                full_audio = self.data_dir / "Audio" / audio_path
            if not full_audio.exists():
                skipped += 1
                continue

            # Need visual features
            image_path_str = clip.get("video_path") or clip.get("image_path", "")
            if not image_path_str:
                skipped += 1
                continue
            p = Path(image_path_str)
            if p.is_absolute():
                img_full_path = str(p)
            elif p.parts and p.parts[0] == "Image":
                img_full_path = str(self.data_dir / p)
            else:
                img_full_path = str(self.data_dir / "Image" / image_path_str)
            if img_full_path not in self.path_to_loc:
                skipped += 1
                continue
            img_loc = self.path_to_loc[img_full_path]
            flip_loc = None
            if self.use_flip and img_full_path in self.flip_path_to_loc:
                flip_loc = self.flip_path_to_loc[img_full_path]

            # Only keep audio_visual events
            av_events = []
            for ev in clip.get("events", []):
                if ev.get("modality") == "audio_visual":
                    eid = ev["event_id"]
                    if eid in self.event_to_idx:
                        av_events.append(ev)

            # Collect audio_only and visual_only events for modality-specific text
            audio_only_events = []
            for ev in clip.get("events", []):
                if ev.get("modality") == "audio_only":
                    eid = ev["event_id"]
                    if eid in self.event_to_idx:
                        audio_only_events.append(ev)
            visual_only_events = []
            for ev in clip.get("events", []):
                if ev.get("modality") == "visual_only":
                    eid = ev["event_id"]
                    if eid in self.event_to_idx:
                        visual_only_events.append(ev)

            if not av_events and not (
                self.allow_text_only_clips
                and (audio_only_events or visual_only_events)
            ):
                skipped += 1
                continue

            self.clips.append(
                {
                    "clip_id": clip_id,
                    "video_id": clip.get("video_id", ""),
                    "channel_id": clip.get("channel_id", ""),
                    "audio_path": str(full_audio),
                    "image_path": img_full_path,
                    "img_loc": img_loc,
                    "flip_loc": flip_loc,
                    "events": av_events,
                    "audio_only_events": audio_only_events,
                    "visual_only_events": visual_only_events,
                    "scene_description": clip.get("scene_description", ""),
                }
            )

        # Batch caches for lazy visual feature loading
        self._cached_batch_idx = None
        self._cached_features = None
        self._cached_batch_idx_flip = None
        self._cached_features_flip = None

        if self.max_slots is None:
            self.max_slots = max(
                [
                    max(
                        len(c["events"]),
                        len(c["events"]) + len(c.get("audio_only_events", [])),
                        len(c["events"]) + len(c.get("visual_only_events", [])),
                    )
                    for c in self.clips
                ],
                default=1,
            )

        print(
            f"CrossModalAVDataset [{split}]: {len(self.clips)} paired clips, "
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
        n_events = min(len(events), self.max_slots)

        # Decide flip (applies to both audio and visual consistently)
        do_flip = (
            self.use_flip
            and clip["flip_loc"] is not None
            and random.random() < self.flip_prob
        )

        # --- Load audio ---
        if self.skip_media:
            audio_wav = torch.zeros(2, 320000)
        else:
            audio_wav = _load_and_pad_audio(clip["audio_path"])
            if do_flip:
                audio_wav = torch.flip(audio_wav, dims=[0])  # swap L/R

        # --- Load visual ---
        if self.skip_media:
            vis_feat = torch.zeros(256, self.embed_dim)
        elif not self.load_visual_features:
            vis_feat = None
        elif do_flip:
            batch_idx, idx_in_batch = clip["flip_loc"]
            vis_feat = self._load_img_batch_flip(batch_idx)[idx_in_batch]
        else:
            batch_idx, idx_in_batch = clip["img_loc"]
            vis_feat = self._load_img_batch(batch_idx)[idx_in_batch]

        # --- Build GT ---
        text_embs = torch.zeros(self.max_slots, self.embed_dim)
        simple_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        annotation_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        spatial_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        hard_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        source_mask = torch.zeros(self.max_slots, dtype=torch.bool)
        azi_labels = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels = torch.zeros(self.max_slots, dtype=torch.long)
        cluster_ids = torch.full((self.max_slots,), -1, dtype=torch.long)
        cluster_ids_audio = torch.full((self.max_slots,), -1, dtype=torch.long)
        cluster_ids_visual = torch.full((self.max_slots,), -1, dtype=torch.long)
        semantic_tags = [""] * self.max_slots
        clause_texts = [""] * self.max_slots
        clause_spatial_texts = [""] * self.max_slots
        valid_clauses = []

        for i in range(n_events):
            ev = events[i]
            eid = ev["event_id"]
            idx = self.event_to_idx[eid]
            text_embs[i] = self._sem_features[idx]
            simple_text_embs[i] = self._simple_sem_features[idx]
            annotation_text_embs[i] = self._annotation_features[idx]
            spatial_text_embs[i] = self._spatial_features[idx]
            hard_text_embs[i] = self._hard_features[idx]
            source_mask[i] = True
            clause_texts[i] = ev.get("combined_anno", "")
            clause_spatial_texts[i] = ev.get("spatial_anno", "") or clause_texts[i]
            semantic_tags[i] = ev.get("semantic_tag", "") or ev.get("object", "") or ""
            cluster_ids[i] = ev.get("cluster_id", -1)
            if clause_texts[i]:
                valid_clauses.append(clause_texts[i])

            azi = ev.get("azimuth", 0.0)
            elev = ev.get("elevation", 0.0)
            dist_m = ev.get("distance_meters", 5.0)

            if do_flip:
                azi = -azi

            # Unified bins: azi+elev from audio system, dist from visual system
            azi_labels[i] = remap_azi_to_detr(azi)
            elev_labels[i] = remap_elev_to_detr(elev)
            dist_labels[i] = vis_distance_to_class(dist_m)

        # Build full_text from ALL events (AV + audio_only + visual_only)
        # to match pre-cached combined_events_features used in Table 1 eval
        all_clauses = list(valid_clauses)
        for ev in clip.get("audio_only_events", []):
            anno = ev.get("combined_anno", "")
            if anno:
                all_clauses.append(anno)
        for ev in clip.get("visual_only_events", []):
            anno = ev.get("combined_anno", "")
            if anno:
                all_clauses.append(anno)
        full_text = "; ".join(all_clauses) if all_clauses else ""

        # --- Modality-specific text (audio_visual + audio_only / visual_only) ---
        audio_text_events = list(events[:n_events]) + clip.get("audio_only_events", [])
        visual_text_events = list(events[:n_events]) + clip.get(
            "visual_only_events", []
        )

        clause_texts_audio = [""] * self.max_slots
        clause_spatial_texts_audio = [""] * self.max_slots
        semantic_tags_audio = [""] * self.max_slots
        source_mask_audio = torch.zeros(self.max_slots, dtype=torch.bool)
        simple_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        annotation_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        spatial_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        hard_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        azi_labels_audio = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels_audio = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels_audio = torch.zeros(self.max_slots, dtype=torch.long)
        valid_audio = []
        for i, ev in enumerate(audio_text_events[: self.max_slots]):
            txt = ev.get("combined_anno", "")
            clause_texts_audio[i] = txt
            clause_spatial_texts_audio[i] = ev.get("spatial_anno", "") or txt
            semantic_tags_audio[i] = ev.get("semantic_tag", "") or ev.get("object", "") or ""
            source_mask_audio[i] = True
            if txt:
                valid_audio.append(txt)
            eid = ev.get("event_id", "")
            if eid in self.event_to_idx:
                feat_idx = self.event_to_idx[eid]
                simple_text_embs_audio[i] = self._simple_sem_features[feat_idx]
                text_embs_audio[i] = self._sem_features[feat_idx]
                annotation_text_embs_audio[i] = self._annotation_features[feat_idx]
                spatial_text_embs_audio[i] = self._spatial_features[feat_idx]
                hard_text_embs_audio[i] = self._hard_features[feat_idx]
            cluster_id = ev.get("cluster_id", -1)
            if cluster_id is None:
                cluster_id = -1
            cluster_ids_audio[i] = int(cluster_id)
            azi = ev.get("azimuth", 0.0)
            elev = ev.get("elevation", 0.0)
            dist_m = ev.get("distance_meters", 5.0)
            if do_flip:
                azi = -azi
            azi_labels_audio[i] = remap_azi_to_detr(azi)
            elev_labels_audio[i] = remap_elev_to_detr(elev)
            dist_labels_audio[i] = vis_distance_to_class(dist_m)
        full_text_audio = "; ".join(valid_audio) if valid_audio else ""

        clause_texts_visual = [""] * self.max_slots
        clause_spatial_texts_visual = [""] * self.max_slots
        semantic_tags_visual = [""] * self.max_slots
        source_mask_visual = torch.zeros(self.max_slots, dtype=torch.bool)
        simple_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        annotation_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        spatial_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        hard_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        azi_labels_visual = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels_visual = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels_visual = torch.zeros(self.max_slots, dtype=torch.long)
        valid_visual = []
        for i, ev in enumerate(visual_text_events[: self.max_slots]):
            txt = ev.get("combined_anno", "")
            clause_texts_visual[i] = txt
            clause_spatial_texts_visual[i] = ev.get("spatial_anno", "") or txt
            semantic_tags_visual[i] = ev.get("semantic_tag", "") or ev.get("object", "") or ""
            source_mask_visual[i] = True
            if txt:
                valid_visual.append(txt)
            eid = ev.get("event_id", "")
            if eid in self.event_to_idx:
                feat_idx = self.event_to_idx[eid]
                simple_text_embs_visual[i] = self._simple_sem_features[feat_idx]
                text_embs_visual[i] = self._sem_features[feat_idx]
                annotation_text_embs_visual[i] = self._annotation_features[feat_idx]
                spatial_text_embs_visual[i] = self._spatial_features[feat_idx]
                hard_text_embs_visual[i] = self._hard_features[feat_idx]
            cluster_id = ev.get("cluster_id", -1)
            if cluster_id is None:
                cluster_id = -1
            cluster_ids_visual[i] = int(cluster_id)
            azi = ev.get("azimuth", 0.0)
            elev = ev.get("elevation", 0.0)
            dist_m = ev.get("distance_meters", 5.0)
            if do_flip:
                azi = -azi
            azi_labels_visual[i] = remap_azi_to_detr(azi)
            elev_labels_visual[i] = remap_elev_to_detr(elev)
            dist_labels_visual[i] = vis_distance_to_class(dist_m)
        full_text_visual = "; ".join(valid_visual) if valid_visual else ""

        # Scene features
        has_scene = clip["clip_id"] in self.scene_clip_to_idx
        if has_scene:
            scene_feat = self._scene_features[self.scene_clip_to_idx[clip["clip_id"]]]
        else:
            scene_feat = torch.zeros(self.embed_dim)

        return {
            "clip_id": clip["clip_id"],
            "image_path": clip["image_path"],
            "audio_wav": audio_wav,
            "vis_features": vis_feat,
            "text_embs": text_embs,
            "simple_text_embs": simple_text_embs,
            "annotation_text_embs": annotation_text_embs,
            "spatial_text_embs": spatial_text_embs,
            "hard_text_embs": hard_text_embs,
            "cluster_ids": cluster_ids,
            "cluster_ids_audio": cluster_ids_audio,
            "cluster_ids_visual": cluster_ids_visual,
            "semantic_tags": semantic_tags,
            "semantic_tags_audio": semantic_tags_audio,
            "semantic_tags_visual": semantic_tags_visual,
            "source_mask": source_mask,
            "n_events": torch.tensor(n_events),
            "azi_labels": azi_labels,
            "elev_labels": elev_labels,
            "dist_labels": dist_labels,
            "scene_feat": scene_feat,
            "has_scene": has_scene,
            "is_flipped": do_flip,
            "scene_description": clip.get("scene_description", ""),
            "clause_texts": clause_texts,
            "clause_spatial_texts": clause_spatial_texts,
            "full_text": full_text,
            "clause_texts_audio": clause_texts_audio,
            "clause_spatial_texts_audio": clause_spatial_texts_audio,
            "source_mask_audio": source_mask_audio,
            "simple_text_embs_audio": simple_text_embs_audio,
            "text_embs_audio": text_embs_audio,
            "annotation_text_embs_audio": annotation_text_embs_audio,
            "spatial_text_embs_audio": spatial_text_embs_audio,
            "hard_text_embs_audio": hard_text_embs_audio,
            "azi_labels_audio": azi_labels_audio,
            "elev_labels_audio": elev_labels_audio,
            "dist_labels_audio": dist_labels_audio,
            "full_text_audio": full_text_audio,
            "clause_texts_visual": clause_texts_visual,
            "clause_spatial_texts_visual": clause_spatial_texts_visual,
            "source_mask_visual": source_mask_visual,
            "simple_text_embs_visual": simple_text_embs_visual,
            "text_embs_visual": text_embs_visual,
            "annotation_text_embs_visual": annotation_text_embs_visual,
            "spatial_text_embs_visual": spatial_text_embs_visual,
            "hard_text_embs_visual": hard_text_embs_visual,
            "azi_labels_visual": azi_labels_visual,
            "elev_labels_visual": elev_labels_visual,
            "dist_labels_visual": dist_labels_visual,
            "full_text_visual": full_text_visual,
            "audio_active": True,
            "visual_active": True,
            "av_contrastive": True,
            "clip_at_enabled": True,
            "clip_vt_enabled": True,
            "batch_at_enabled": True,
            "batch_vt_enabled": True,
            "audio_conf_positive_only": False,
            "visual_conf_positive_only": False,
            "xbatch_av_enabled": True,
            "xbatch_at_enabled": True,
            "xbatch_vt_enabled": True,
            "is_sphere": False,
        }


def crossmodal_collate_fn(batch):
    result = {
        "clip_ids": [s["clip_id"] for s in batch],
        "image_paths": [s["image_path"] for s in batch] if "image_path" in batch[0] else [],
        "audio_wav": torch.stack([s["audio_wav"] for s in batch]),
        "vis_features": torch.stack([s["vis_features"] for s in batch]),
        "text_embs": torch.stack([s["text_embs"] for s in batch]),
        "source_mask": torch.stack([s["source_mask"] for s in batch]),
        "n_events": torch.stack([s["n_events"] for s in batch]),
        "azi_labels": torch.stack([s["azi_labels"] for s in batch]),
        "elev_labels": torch.stack([s["elev_labels"] for s in batch]),
        "dist_labels": torch.stack([s["dist_labels"] for s in batch]),
        "scene_feat": torch.stack([s["scene_feat"] for s in batch]),
        "has_scene": torch.tensor([s["has_scene"] for s in batch]),
        "is_flipped": torch.tensor([s["is_flipped"] for s in batch]),
    }
    if "event_id" in batch[0]:
        result["event_ids"] = [s["event_id"] for s in batch]
    if "simple_text_embs" in batch[0]:
        result["simple_text_embs"] = torch.stack([s["simple_text_embs"] for s in batch])
    if "annotation_text_embs" in batch[0]:
        result["annotation_text_embs"] = torch.stack(
            [s["annotation_text_embs"] for s in batch]
        )
    if "spatial_text_embs" in batch[0]:
        result["spatial_text_embs"] = torch.stack(
            [s["spatial_text_embs"] for s in batch]
        )
    if "hard_text_embs" in batch[0]:
        result["hard_text_embs"] = torch.stack([s["hard_text_embs"] for s in batch])
    if "cluster_ids" in batch[0]:
        result["cluster_ids"] = torch.stack([s["cluster_ids"] for s in batch])
    if "cluster_ids_audio" in batch[0]:
        result["cluster_ids_audio"] = torch.stack(
            [s["cluster_ids_audio"] for s in batch]
        )
    if "cluster_ids_visual" in batch[0]:
        result["cluster_ids_visual"] = torch.stack(
            [s["cluster_ids_visual"] for s in batch]
        )
    if "is_base" in batch[0]:
        result["is_base"] = torch.tensor([s.get("is_base", True) for s in batch])
    if "source_object_id" in batch[0]:
        result["source_object_ids"] = [s["source_object_id"] for s in batch]
    if "object_id" in batch[0]:
        result["object_ids"] = [s["object_id"] for s in batch]
    if "query_key" in batch[0]:
        result["query_keys"] = [s["query_key"] for s in batch]
    if "scene_description" in batch[0]:
        result["scene_descriptions"] = [s["scene_description"] for s in batch]
    for key in [
        "audio_active",
        "visual_active",
        "av_contrastive",
        "clip_at_enabled",
        "clip_vt_enabled",
        "batch_at_enabled",
        "batch_vt_enabled",
        "audio_conf_positive_only",
        "visual_conf_positive_only",
        "xbatch_av_enabled",
        "xbatch_at_enabled",
        "xbatch_vt_enabled",
        "is_sphere",
    ]:
        if key in batch[0]:
            result[key] = torch.tensor([bool(s.get(key, False)) for s in batch])
    if "clause_texts" in batch[0]:
        result["clause_texts"] = [s["clause_texts"] for s in batch]
        if "semantic_tags" in batch[0]:
            result["semantic_tags"] = [s["semantic_tags"] for s in batch]
        if "clause_spatial_texts" in batch[0]:
            result["clause_spatial_texts"] = [s["clause_spatial_texts"] for s in batch]
        result["full_texts"] = [s["full_text"] for s in batch]
    if "clause_texts_audio" in batch[0]:
        result["clause_texts_audio"] = [s["clause_texts_audio"] for s in batch]
        if "semantic_tags_audio" in batch[0]:
            result["semantic_tags_audio"] = [s["semantic_tags_audio"] for s in batch]
        if "clause_spatial_texts_audio" in batch[0]:
            result["clause_spatial_texts_audio"] = [
                s["clause_spatial_texts_audio"] for s in batch
            ]
        result["source_mask_audio"] = torch.stack(
            [s["source_mask_audio"] for s in batch]
        )
        result["full_texts_audio"] = [s["full_text_audio"] for s in batch]
        result["clause_texts_visual"] = [s["clause_texts_visual"] for s in batch]
        if "semantic_tags_visual" in batch[0]:
            result["semantic_tags_visual"] = [s["semantic_tags_visual"] for s in batch]
        if "clause_spatial_texts_visual" in batch[0]:
            result["clause_spatial_texts_visual"] = [
                s["clause_spatial_texts_visual"] for s in batch
            ]
        result["source_mask_visual"] = torch.stack(
            [s["source_mask_visual"] for s in batch]
        )
        result["full_texts_visual"] = [s["full_text_visual"] for s in batch]
    if "text_embs_audio" in batch[0]:
        if "simple_text_embs_audio" in batch[0]:
            result["simple_text_embs_audio"] = torch.stack(
                [s["simple_text_embs_audio"] for s in batch]
            )
        result["text_embs_audio"] = torch.stack([s["text_embs_audio"] for s in batch])
        if "annotation_text_embs_audio" in batch[0]:
            result["annotation_text_embs_audio"] = torch.stack(
                [s["annotation_text_embs_audio"] for s in batch]
            )
        if "spatial_text_embs_audio" in batch[0]:
            result["spatial_text_embs_audio"] = torch.stack(
                [s["spatial_text_embs_audio"] for s in batch]
            )
        if "hard_text_embs_audio" in batch[0]:
            result["hard_text_embs_audio"] = torch.stack(
                [s["hard_text_embs_audio"] for s in batch]
            )
        result["azi_labels_audio"] = torch.stack([s["azi_labels_audio"] for s in batch])
        result["elev_labels_audio"] = torch.stack(
            [s["elev_labels_audio"] for s in batch]
        )
        result["dist_labels_audio"] = torch.stack(
            [s["dist_labels_audio"] for s in batch]
        )
        if "simple_text_embs_visual" in batch[0]:
            result["simple_text_embs_visual"] = torch.stack(
                [s["simple_text_embs_visual"] for s in batch]
            )
        result["text_embs_visual"] = torch.stack([s["text_embs_visual"] for s in batch])
        if "annotation_text_embs_visual" in batch[0]:
            result["annotation_text_embs_visual"] = torch.stack(
                [s["annotation_text_embs_visual"] for s in batch]
            )
        if "spatial_text_embs_visual" in batch[0]:
            result["spatial_text_embs_visual"] = torch.stack(
                [s["spatial_text_embs_visual"] for s in batch]
            )
        if "hard_text_embs_visual" in batch[0]:
            result["hard_text_embs_visual"] = torch.stack(
                [s["hard_text_embs_visual"] for s in batch]
            )
        result["azi_labels_visual"] = torch.stack(
            [s["azi_labels_visual"] for s in batch]
        )
        result["elev_labels_visual"] = torch.stack(
            [s["elev_labels_visual"] for s in batch]
        )
        result["dist_labels_visual"] = torch.stack(
            [s["dist_labels_visual"] for s in batch]
        )
    return result


# =============================================================================
# Sphere360 Cross-Modal Dataset
# =============================================================================


class CrossModalSphere360Dataset(Dataset):
    """Event-based sphere360 dataset for mixed AV training.

    Each row in sphere360 JSON already corresponds to one augmented event variant
    with its own image/audio pair and spatial label. We keep all selected rows in
    the shared AV batch and rely on per-sample masks to control which losses fire.
    """

    def __init__(
        self,
        data_dir,
        feat_dir,
        split="train",
        max_slots=50,
        use_flip=True,
        flip_prob=0.5,
        skip_media=False,
        load_visual_features=True,
        include_modalities=None,
        front_only=False,
        elev_min=None,
        elev_max=None,
    ):
        self.data_dir = Path(data_dir)
        self.feat_dir = Path(feat_dir)
        self.split = split
        self.max_slots = max_slots
        self.is_train = split == "train"
        self.use_flip = False
        self.flip_prob = flip_prob
        self.skip_media = skip_media
        self.load_visual_features = load_visual_features
        if include_modalities is None:
            include_modalities = (
                {"audio_visual", "audio_only", "visual_only"}
                if self.is_train
                else {"audio_visual"}
            )
        self.include_modalities = set(include_modalities)
        self.front_only = bool(front_only)
        self.elev_min = elev_min
        self.elev_max = elev_max

        # --- Load JSON ---
        json_path = _resolve_sphere_split_json(self.data_dir, split, self.feat_dir)
        with open(json_path) as f:
            raw_data = json.load(f)

        # --- Load text features ---
        text_feat_path = _resolve_split_feature_file(
            self.feat_dir / "text_features", split, "text_features.pt"
        )
        text_data = load_tensor_mmap(text_feat_path, weights_only=False)
        self.text_emb_map = {}
        self.simple_text_emb_map = {}
        self.annotation_text_emb_map = {}
        self.spatial_text_emb_map = {}
        self.hard_text_emb_map = {}
        event_ids = text_data.get("event_ids", [])
        feats = text_data["semantic_features"]
        simple_feats = (
            text_data["simple_semantic_features"]
            if "simple_semantic_features" in text_data
            else feats
        )
        annotation_feats = (
            text_data["annotation_features"]
            if "annotation_features" in text_data
            else feats
        )
        spatial_feats = (
            text_data["spatial_features"]
            if "spatial_features" in text_data
            else annotation_feats
        )
        hard_feats = (
            text_data["hard_features"]
            if "hard_features" in text_data
            else spatial_feats
        )
        for i, eid in enumerate(event_ids):
            self.text_emb_map[eid] = feats[i]
            self.simple_text_emb_map[eid] = simple_feats[i]
            self.annotation_text_emb_map[eid] = annotation_feats[i]
            self.spatial_text_emb_map[eid] = spatial_feats[i]
            self.hard_text_emb_map[eid] = hard_feats[i]
        self.embed_dim = feats.shape[1]

        # --- Load scene features (scene_description encoding for clip-level A↔T/V↔T) ---
        scene_path = _resolve_split_feature_file(
            self.feat_dir / "text_features", split, "scene_features.pt"
        )
        self.scene_emb_map = {}
        if scene_path.exists():
            sc = load_tensor_mmap(scene_path, weights_only=False)
            for i, cid in enumerate(sc["clip_ids"]):
                self.scene_emb_map[cid] = sc["scene_features"][i]

        # --- Visual feature index ---
        vis_feat_dir = self.feat_dir / "siglip2_trunk_features"
        self.vis_batch_files = sorted(vis_feat_dir.glob("feat_batch_*.pt"))
        cache_path = vis_feat_dir / "path_to_loc_index.pt"
        self.path_to_loc = build_or_load_path_index(self.vis_batch_files, cache_path)

        # Sphere already contains explicit view augmentation. Keep flip optional,
        # but default training scripts can leave it disabled.
        if self.use_flip:
            flip_dir = self.feat_dir / "siglip2_trunk_features_flip"
            self.flip_batch_files = sorted(flip_dir.glob("feat_batch_*.pt"))
            if self.flip_batch_files:
                flip_cache = flip_dir / "path_to_loc_index.pt"
                self.flip_path_to_loc = build_or_load_path_index(
                    self.flip_batch_files, flip_cache
                )
            else:
                self.flip_path_to_loc = {}
        else:
            self.flip_batch_files = []
            self.flip_path_to_loc = {}

        # --- Build samples (each = one event row / one augmented variant) ---
        self.samples = []
        skipped = 0
        for clip in raw_data:
            cid = clip["clip_id"]
            scene_description = clip.get("scene_description", "")
            if not scene_description:
                scene_description = clip.get("clip_meta", {}).get("scene_description", "")
            for ev in clip.get("events", []):
                modality = ev.get("modality", "")
                if modality not in self.include_modalities:
                    continue
                if self.front_only and not _is_sphere_front_event(ev, max_abs_azi=90.0):
                    skipped += 1
                    continue
                if not _is_sphere_elev_event(ev, self.elev_min, self.elev_max):
                    skipped += 1
                    continue
                eid = ev.get("event_id", "")
                if eid not in self.text_emb_map:
                    skipped += 1
                    continue
                audio_rel = ev.get("audio_path", "")
                image_rel = ev.get("image_path") or ev.get("video_path", "")
                if not audio_rel or not image_rel:
                    skipped += 1
                    continue
                if audio_rel.startswith("data/"):
                    audio_rel = audio_rel[len("data/") :]
                if image_rel.startswith("data/"):
                    image_rel = image_rel[len("data/") :]
                full_audio = self.data_dir / audio_rel
                full_image = str(self.data_dir / image_rel)
                if not full_audio.exists() or full_image not in self.path_to_loc:
                    skipped += 1
                    continue
                self.samples.append(
                    {
                        "clip_id": cid,
                        "event_id": eid,
                        "object_id": ev.get("object_id", ""),
                        "audio_path": str(full_audio),
                        "image_path": full_image,
                        "img_loc": self.path_to_loc[full_image],
                        "flip_loc": self.flip_path_to_loc.get(full_image),
                        "event": ev,
                        "modality": modality,
                        "scene_description": scene_description,
                    }
                )

        self._cached_batch_idx = None
        self._cached_features = None
        self._cached_batch_idx_flip = None
        self._cached_features_flip = None
        self._event_to_av_indices = defaultdict(list)
        for sample_idx, sample in enumerate(self.samples):
            if sample.get("modality") == "audio_visual":
                self._event_to_av_indices[sample["event_id"]].append(sample_idx)

        if self.max_slots is None:
            self.max_slots = 1

        print(
            f"CrossModalSphere360Dataset [{split}]: {len(self.samples)} event samples "
            f"(modalities={sorted(self.include_modalities)}, "
            f"front_only={self.front_only}, "
            f"elev_range={self.elev_min}..{self.elev_max}, "
            f"max_slots={self.max_slots}), skipped {skipped}"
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
        return len(self.samples)

    @staticmethod
    def _signed_circular_delta(src, dst, n_bins):
        raw = (int(dst) - int(src)) % int(n_bins)
        if raw > n_bins // 2:
            raw -= n_bins
        return raw

    @staticmethod
    def _empty_pair_fields(item):
        return {
            "pair_available": False,
            "pair_audio_wav": torch.zeros_like(item["audio_wav"]),
            "pair_vis_features": torch.zeros_like(item["vis_features"]),
            "pair_source_mask": torch.zeros_like(item["source_mask"]),
            "pair_azi_labels": torch.zeros_like(item["azi_labels"]),
            "pair_elev_labels": torch.zeros_like(item["elev_labels"]),
            "pair_delta_azi": torch.tensor(0, dtype=torch.long),
            "pair_delta_elev": torch.tensor(0, dtype=torch.long),
        }

    def _sample_pair_index(self, sample_idx):
        sample = self.samples[sample_idx]
        event_indices = self._event_to_av_indices.get(sample["event_id"], [])
        if sample.get("modality") != "audio_visual" or len(event_indices) < 2:
            return None
        choices = [idx for idx in event_indices if idx != sample_idx]
        if not choices:
            return None
        return random.choice(choices)

    def _build_item(self, sample):
        ev = sample["event"]
        modality = sample["modality"]
        n_events = 1

        do_flip = (
            self.use_flip
            and sample["flip_loc"] is not None
            and random.random() < self.flip_prob
        )

        # Audio
        if self.skip_media:
            audio_wav = torch.zeros(2, 320000)
        else:
            audio_wav = _load_and_pad_audio(sample["audio_path"])
            if do_flip:
                audio_wav = torch.flip(audio_wav, dims=[0])

        # Visual
        if self.skip_media:
            vis_feat = torch.zeros(256, self.embed_dim)
        elif not self.load_visual_features:
            vis_feat = None
        elif do_flip:
            batch_idx, idx_in_batch = sample["flip_loc"]
            vis_feat = self._load_img_batch_flip(batch_idx)[idx_in_batch]
        else:
            batch_idx, idx_in_batch = sample["img_loc"]
            vis_feat = self._load_img_batch(batch_idx)[idx_in_batch]

        # GT
        text_embs = torch.zeros(self.max_slots, self.embed_dim)
        simple_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        annotation_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        spatial_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        hard_text_embs = torch.zeros(self.max_slots, self.embed_dim)
        source_mask = torch.zeros(self.max_slots, dtype=torch.bool)
        azi_labels = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels = torch.zeros(self.max_slots, dtype=torch.long)
        cluster_ids = torch.full((self.max_slots,), -1, dtype=torch.long)
        cluster_ids_audio = torch.full((self.max_slots,), -1, dtype=torch.long)
        cluster_ids_visual = torch.full((self.max_slots,), -1, dtype=torch.long)
        semantic_tags = [""] * self.max_slots
        semantic_tags_audio = [""] * self.max_slots
        semantic_tags_visual = [""] * self.max_slots
        clause_texts = [""] * self.max_slots
        clause_spatial_texts = [""] * self.max_slots
        eid = ev["event_id"]
        text_embs[0] = self.text_emb_map[eid]
        if eid in self.simple_text_emb_map:
            simple_text_embs[0] = self.simple_text_emb_map[eid]
        if eid in self.annotation_text_emb_map:
            annotation_text_embs[0] = self.annotation_text_emb_map[eid]
        if eid in self.spatial_text_emb_map:
            spatial_text_embs[0] = self.spatial_text_emb_map[eid]
        if eid in self.hard_text_emb_map:
            hard_text_embs[0] = self.hard_text_emb_map[eid]
        source_mask[0] = True
        clause_texts[0] = ev.get("combined_anno", "")
        clause_spatial_texts[0] = ev.get("spatial_anno", "") or clause_texts[0]
        semantic_tags[0] = ev.get("semantic_tag", "") or ev.get("object", "") or ""
        cluster_id = ev.get("cluster_id", -1)
        if cluster_id is None:
            cluster_id = -1
        cluster_ids[0] = int(cluster_id)

        azi = ev.get("azimuth", 0.0)
        elev = ev.get("elevation", 0.0)
        dist_m = ev.get("distance_meters", 5.0)
        if do_flip:
            azi = -azi
        azi_labels[0] = remap_azi_to_detr(azi)
        elev_labels[0] = remap_elev_to_detr(elev)
        dist_labels[0] = vis_distance_to_class(dist_m)

        full_text = clause_texts[0] if clause_texts[0] else ""

        clause_texts_audio = [""] * self.max_slots
        clause_spatial_texts_audio = [""] * self.max_slots
        source_mask_audio = torch.zeros(self.max_slots, dtype=torch.bool)
        simple_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        annotation_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        spatial_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        hard_text_embs_audio = torch.zeros(self.max_slots, self.embed_dim)
        azi_labels_audio = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels_audio = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels_audio = torch.zeros(self.max_slots, dtype=torch.long)
        if modality in {"audio_visual", "audio_only"}:
            clause_texts_audio[0] = clause_texts[0]
            clause_spatial_texts_audio[0] = clause_spatial_texts[0]
            semantic_tags_audio[0] = semantic_tags[0]
            source_mask_audio[0] = True
            simple_text_embs_audio[0] = simple_text_embs[0]
            text_embs_audio[0] = text_embs[0]
            annotation_text_embs_audio[0] = annotation_text_embs[0]
            spatial_text_embs_audio[0] = spatial_text_embs[0]
            hard_text_embs_audio[0] = hard_text_embs[0]
            azi_labels_audio[0] = azi_labels[0]
            elev_labels_audio[0] = elev_labels[0]
            dist_labels_audio[0] = dist_labels[0]
            cluster_ids_audio[0] = cluster_ids[0]
        full_text_audio = clause_texts_audio[0] if clause_texts_audio[0] else ""

        clause_texts_visual = [""] * self.max_slots
        clause_spatial_texts_visual = [""] * self.max_slots
        source_mask_visual = torch.zeros(self.max_slots, dtype=torch.bool)
        simple_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        annotation_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        spatial_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        hard_text_embs_visual = torch.zeros(self.max_slots, self.embed_dim)
        azi_labels_visual = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels_visual = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels_visual = torch.zeros(self.max_slots, dtype=torch.long)
        if modality in {"audio_visual", "visual_only"}:
            clause_texts_visual[0] = clause_texts[0]
            clause_spatial_texts_visual[0] = clause_spatial_texts[0]
            semantic_tags_visual[0] = semantic_tags[0]
            source_mask_visual[0] = True
            simple_text_embs_visual[0] = simple_text_embs[0]
            text_embs_visual[0] = text_embs[0]
            annotation_text_embs_visual[0] = annotation_text_embs[0]
            spatial_text_embs_visual[0] = spatial_text_embs[0]
            hard_text_embs_visual[0] = hard_text_embs[0]
            azi_labels_visual[0] = azi_labels[0]
            elev_labels_visual[0] = elev_labels[0]
            dist_labels_visual[0] = dist_labels[0]
            cluster_ids_visual[0] = cluster_ids[0]
        full_text_visual = clause_texts_visual[0] if clause_texts_visual[0] else ""

        has_scene = sample["clip_id"] in self.scene_emb_map
        scene_feat = (
            self.scene_emb_map[sample["clip_id"]]
            if has_scene
            else torch.zeros(self.embed_dim)
        )
        audio_active = modality in {"audio_visual", "audio_only"}
        visual_active = modality in {"audio_visual", "visual_only"}
        av_contrastive = modality == "audio_visual"

        return {
            "clip_id": sample["clip_id"],
            "event_id": sample["event_id"],
            "object_id": sample["object_id"],
            "query_key": f"{sample['audio_path']}::{sample['image_path']}",
            "image_path": sample["image_path"],
            "audio_wav": audio_wav,
            "vis_features": vis_feat,
            "text_embs": text_embs,
            "simple_text_embs": simple_text_embs,
            "annotation_text_embs": annotation_text_embs,
            "spatial_text_embs": spatial_text_embs,
            "hard_text_embs": hard_text_embs,
            "cluster_ids": cluster_ids,
            "cluster_ids_audio": cluster_ids_audio,
            "cluster_ids_visual": cluster_ids_visual,
            "semantic_tags": semantic_tags,
            "semantic_tags_audio": semantic_tags_audio,
            "semantic_tags_visual": semantic_tags_visual,
            "source_mask": source_mask,
            "n_events": torch.tensor(n_events),
            "azi_labels": azi_labels,
            "elev_labels": elev_labels,
            "dist_labels": dist_labels,
            "scene_feat": scene_feat,
            "has_scene": has_scene,
            "is_flipped": do_flip,
            "is_base": True,
            "source_object_id": sample["event_id"],
            "scene_description": sample.get("scene_description", ""),
            "clause_texts": clause_texts,
            "clause_spatial_texts": clause_spatial_texts,
            "full_text": full_text,
            "clause_texts_audio": clause_texts_audio,
            "clause_spatial_texts_audio": clause_spatial_texts_audio,
            "source_mask_audio": source_mask_audio,
            "full_text_audio": full_text_audio,
            "simple_text_embs_audio": simple_text_embs_audio,
            "annotation_text_embs_audio": annotation_text_embs_audio,
            "spatial_text_embs_audio": spatial_text_embs_audio,
            "hard_text_embs_audio": hard_text_embs_audio,
            "clause_texts_visual": clause_texts_visual,
            "clause_spatial_texts_visual": clause_spatial_texts_visual,
            "source_mask_visual": source_mask_visual,
            "simple_text_embs_visual": simple_text_embs_visual,
            "text_embs_audio": text_embs_audio,
            "azi_labels_audio": azi_labels_audio,
            "elev_labels_audio": elev_labels_audio,
            "dist_labels_audio": dist_labels_audio,
            "text_embs_visual": text_embs_visual,
            "annotation_text_embs_visual": annotation_text_embs_visual,
            "spatial_text_embs_visual": spatial_text_embs_visual,
            "hard_text_embs_visual": hard_text_embs_visual,
            "azi_labels_visual": azi_labels_visual,
            "elev_labels_visual": elev_labels_visual,
            "dist_labels_visual": dist_labels_visual,
            "full_text_visual": full_text_visual,
            "audio_active": audio_active,
            "visual_active": visual_active,
            "av_contrastive": av_contrastive,
            "clip_at_enabled": False,
            "clip_vt_enabled": False,
            "batch_at_enabled": False,
            "batch_vt_enabled": False,
            "audio_conf_positive_only": audio_active,
            "visual_conf_positive_only": visual_active,
            "xbatch_av_enabled": av_contrastive,
            "xbatch_at_enabled": False,
            "xbatch_vt_enabled": False,
            "is_sphere": True,
        }

    def __getitem__(self, idx):
        item = self._build_item(self.samples[idx])

        if not self.is_train:
            item.update(self._empty_pair_fields(item))
            return item

        pair_idx = self._sample_pair_index(idx)
        if pair_idx is None:
            item.update(self._empty_pair_fields(item))
            return item

        pair_item = self._build_item(self.samples[pair_idx])
        item.update(
            {
                "pair_available": True,
                "pair_audio_wav": pair_item["audio_wav"],
                "pair_vis_features": pair_item["vis_features"],
                "pair_source_mask": pair_item["source_mask"],
                "pair_azi_labels": pair_item["azi_labels"],
                "pair_elev_labels": pair_item["elev_labels"],
                "pair_delta_azi": torch.tensor(
                    self._signed_circular_delta(
                        item["azi_labels"][0].item(), pair_item["azi_labels"][0].item(), 14
                    ),
                    dtype=torch.long,
                ),
                "pair_delta_elev": torch.tensor(
                    int(pair_item["elev_labels"][0].item())
                    - int(item["elev_labels"][0].item()),
                    dtype=torch.long,
                ),
            }
        )
        return item
