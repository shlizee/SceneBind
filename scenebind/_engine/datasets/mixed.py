#!/usr/bin/env python3
"""Mixed dataset: stochastic sampling from multiple sources, unified collate, and builder.

All imports are local — no external project dependencies.
"""

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .audiocaps_dataset import AudioCapsCachedDataset
from .av_dataset import CrossModalAVDataset, CrossModalSphere360Dataset
from .rir_dataset import CachedRIRValDataset, RIRMultiSourceDataset
from .text_dataset import (
    filter_clean_clause_scenes,
    load_all_jsonl,
    Scene1MClauseDataset,
)
from .visual_dataset import Data2SampleVisualDataset


def _default_sphere_feat_dir(sphere_dir):
    sphere_dir = Path(sphere_dir)
    sibling = sphere_dir.parent / "sphere360_preprocessed_files"
    if sibling.exists():
        return str(sibling)
    return str(sphere_dir / "features")


# ---------------------------------------------------------------------------
# Tag wrapper
# ---------------------------------------------------------------------------


class TaggedDatasetWrapper(Dataset):
    """Wraps a dataset and adds a 'data_source' tag to each sample."""

    def __init__(self, dataset, source_tag, display_name=None):
        self.dataset = dataset
        self.source_tag = source_tag
        self._display_name = display_name or source_tag

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        sample["data_source"] = self.source_tag
        return sample


class AudioOnlyAVWrapper(Dataset):
    """Wraps a CrossModalAV/Sphere360 dataset, extracting only the audio
    portion and remapping fields to be RIR-compatible for audio-only training.

    Maps: n_events -> n_sources, drops vis_features/scene_feat/clause_texts.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        s = self.dataset[idx]
        return {
            "source": "rir",
            "has_spatial": True,
            "audio_wav": s["audio_wav"],
            "n_sources": (
                s["n_events"].item()
                if isinstance(s["n_events"], torch.Tensor)
                else s["n_events"]
            ),
            "text_embs": s["text_embs"],
            "source_mask": s["source_mask"],
            "azi_labels": s["azi_labels"],
            "elev_labels": s["elev_labels"],
            "dist_labels": s["dist_labels"],
        }


class VisualOnlyAVWrapper(Dataset):
    """Wraps a CrossModalAV/Sphere360 dataset, extracting only the visual
    portion for visual-only training. Drops audio_wav/clause_texts.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        s = self.dataset[idx]
        return {
            "vis_features": s["vis_features"],
            "text_embs": s["text_embs"],
            "source_mask": s["source_mask"],
            "n_events": s["n_events"],
            "azi_labels": s["azi_labels"],
            "elev_labels": s["elev_labels"],
            "dist_labels": s["dist_labels"],
            "scene_feat": s["scene_feat"],
            "has_scene": s["has_scene"],
            "is_flipped": s["is_flipped"],
            "dist_reliable": s.get("dist_reliable", True),
        }


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------


def _stack_tensor_list(values):
    shapes = [tuple(v.shape) for v in values]
    if len(set(shapes)) == 1:
        return torch.stack(values)
    ref_tail = shapes[0][1:]
    if all(shape[1:] == ref_tail for shape in shapes):
        max_len = max(shape[0] for shape in shapes)
        padded = []
        for value in values:
            out = value.new_zeros((max_len, *value.shape[1:]))
            out[: value.shape[0]] = value
            padded.append(out)
        return torch.stack(padded)
    return torch.stack(values)


def _stack(samples, key):
    return _stack_tensor_list([s[key] for s in samples])


def _first_value(samples, key):
    for sample in samples:
        if key in sample:
            return sample[key]
    return None


def joint_collate_fn(batch):
    """Collate a mixed batch, grouping by data_source."""
    groups = {}
    for s in batch:
        groups.setdefault(s["data_source"], []).append(s)

    result = {"sources": list(groups.keys())}

    av = groups.get("av", [])
    if av:
        result["av"] = {
            "audio_wav": _stack(av, "audio_wav"),
            "vis_features": _stack(av, "vis_features"),
            "text_embs": _stack(av, "text_embs"),
            "source_mask": _stack(av, "source_mask"),
            "n_events": _stack(av, "n_events"),
            "azi_labels": _stack(av, "azi_labels"),
            "elev_labels": _stack(av, "elev_labels"),
            "dist_labels": _stack(av, "dist_labels"),
            "scene_feat": _stack(av, "scene_feat"),
            "has_scene": torch.tensor([s["has_scene"] for s in av]),
            "is_flipped": torch.tensor([s["is_flipped"] for s in av]),
        }
        if any("simple_text_embs" in s for s in av):
            result["av"]["simple_text_embs"] = _stack_tensor_list(
                [
                    s.get("simple_text_embs", torch.zeros_like(s["text_embs"]))
                    for s in av
                ]
            )
        if any("cluster_ids" in s for s in av):
            result["av"]["cluster_ids"] = _stack_tensor_list(
                [
                    s.get(
                        "cluster_ids",
                        torch.full_like(s["azi_labels"], -1, dtype=torch.long),
                    )
                    for s in av
                ]
            )
        if any("event_id" in s for s in av):
            result["av"]["event_ids"] = [s.get("event_id", "") for s in av]
        if any("object_id" in s for s in av):
            result["av"]["object_ids"] = [s.get("object_id", "") for s in av]
        if any("source_object_id" in s for s in av):
            result["av"]["source_object_ids"] = [
                s.get("source_object_id", "") for s in av
            ]
        # Text annotations for training text model on AV data
        if "clause_texts" in av[0]:
            result["av"]["clause_texts"] = [s["clause_texts"] for s in av]
            result["av"]["full_texts"] = [s.get("full_text", "") for s in av]
        if "clause_texts_audio" in av[0]:
            result["av"]["clause_texts_audio"] = [s["clause_texts_audio"] for s in av]
            result["av"]["source_mask_audio"] = _stack(av, "source_mask_audio")
            result["av"]["full_texts_audio"] = [s.get("full_text_audio", "") for s in av]
            result["av"]["clause_texts_visual"] = [
                s["clause_texts_visual"] for s in av
            ]
            result["av"]["source_mask_visual"] = _stack(av, "source_mask_visual")
            result["av"]["full_texts_visual"] = [
                s.get("full_text_visual", "") for s in av
            ]
        if "text_embs_audio" in av[0]:
            result["av"]["text_embs_audio"] = _stack(av, "text_embs_audio")
            result["av"]["azi_labels_audio"] = _stack(av, "azi_labels_audio")
            result["av"]["elev_labels_audio"] = _stack(av, "elev_labels_audio")
            result["av"]["dist_labels_audio"] = _stack(av, "dist_labels_audio")
            result["av"]["text_embs_visual"] = _stack(av, "text_embs_visual")
            result["av"]["azi_labels_visual"] = _stack(av, "azi_labels_visual")
            result["av"]["elev_labels_visual"] = _stack(av, "elev_labels_visual")
            result["av"]["dist_labels_visual"] = _stack(av, "dist_labels_visual")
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
            "pair_available",
        ]:
            if any(key in s for s in av):
                result["av"][key] = torch.tensor([bool(s.get(key, False)) for s in av])
        for key in [
            "pair_audio_wav",
            "pair_vis_features",
            "pair_source_mask",
            "pair_azi_labels",
            "pair_elev_labels",
            "pair_delta_azi",
            "pair_delta_elev",
        ]:
            if not any(key in s for s in av):
                continue
            values = []
            for s in av:
                if key in s:
                    values.append(s[key])
                elif key == "pair_audio_wav":
                    values.append(torch.zeros_like(s["audio_wav"]))
                elif key == "pair_vis_features":
                    values.append(torch.zeros_like(s["vis_features"]))
                elif key == "pair_source_mask":
                    values.append(torch.zeros_like(s["source_mask"]))
                elif key == "pair_azi_labels":
                    values.append(torch.zeros_like(s["azi_labels"]))
                elif key == "pair_elev_labels":
                    values.append(torch.zeros_like(s["elev_labels"]))
                else:
                    values.append(torch.tensor(0, dtype=torch.long))
            result["av"][key] = _stack_tensor_list(values)

    rir = groups.get("rir", [])
    if rir:
        result["rir"] = {
            "audio_wav": _stack(rir, "audio_wav"),
            "text_embs": _stack(rir, "text_embs"),
            "source_mask": _stack(rir, "source_mask"),
            "n_sources": torch.tensor([s["n_sources"] for s in rir]),
            "azi_labels": _stack(rir, "azi_labels"),
            "elev_labels": _stack(rir, "elev_labels"),
            "dist_labels": _stack(rir, "dist_labels"),
        }

    # Binaural audio from data_2sample (audio-only mode)
    binaural = groups.get("binaural", [])
    if binaural:
        result["binaural"] = {
            "audio_wav": _stack(binaural, "audio_wav"),
            "text_embs": _stack(binaural, "text_embs"),
            "source_mask": _stack(binaural, "source_mask"),
            "n_sources": torch.tensor([s["n_sources"] for s in binaural]),
            "azi_labels": _stack(binaural, "azi_labels"),
            "elev_labels": _stack(binaural, "elev_labels"),
            "dist_labels": _stack(binaural, "dist_labels"),
        }

    # Sphere360 audio (audio-only mode)
    sphere = groups.get("sphere", [])
    if sphere:
        result["sphere"] = {
            "audio_wav": _stack(sphere, "audio_wav"),
            "text_embs": _stack(sphere, "text_embs"),
            "source_mask": _stack(sphere, "source_mask"),
            "n_sources": torch.tensor([s["n_sources"] for s in sphere]),
            "azi_labels": _stack(sphere, "azi_labels"),
            "elev_labels": _stack(sphere, "elev_labels"),
            "dist_labels": _stack(sphere, "dist_labels"),
        }

    ac = groups.get("audiocaps", [])
    if ac:
        audio_keys = [s.get("audio_key") for s in ac]
        if all(key is not None for key in audio_keys) and len(set(audio_keys)) != len(
            audio_keys
        ):
            raise ValueError("AudioCaps batch contains duplicate audio items")
        n_key = "ac_n_events" if "ac_n_events" in ac[0] else "n_events"
        result["audiocaps"] = {
            "audio_wav": _stack(ac, "audio_wav"),
            "caption_emb": _stack(ac, "caption_emb"),
            "event_emb": _stack(ac, "event_emb"),
            "event_mask": _stack(ac, "event_mask"),
            "n_events": _stack(ac, n_key),
        }

    vis = groups.get("visual", [])
    if vis:
        result["visual"] = {
            "vis_features": _stack(vis, "vis_features"),
            "text_embs": _stack(vis, "text_embs"),
            "source_mask": _stack(vis, "source_mask"),
            "n_events": _stack(vis, "n_events"),
            "azi_labels": _stack(vis, "azi_labels"),
            "elev_labels": _stack(vis, "elev_labels"),
            "dist_labels": _stack(vis, "dist_labels"),
            "scene_feat": _stack(vis, "scene_feat"),
            "has_scene": torch.tensor([s["has_scene"] for s in vis]),
            "is_flipped": torch.tensor([s["is_flipped"] for s in vis]),
            "dist_reliable": torch.tensor([s.get("dist_reliable", True) for s in vis]),
        }

    txt = groups.get("text", [])
    if txt:
        result["text"] = {
            "clause_texts": [s["clause_texts"] for s in txt],
            "target_texts": [s["target_texts"] for s in txt],
            "source_mask": _stack(txt, "source_mask"),
            "azi_labels": _stack(txt, "azi_labels"),
            "elev_labels": _stack(txt, "elev_labels"),
            "dist_labels": _stack(txt, "dist_labels"),
            "n_events": _stack(txt, "n_events"),
        }

    return result


# ---------------------------------------------------------------------------
# Mixed dataset
# ---------------------------------------------------------------------------


class MixedSourceDataset(Dataset):
    """Stochastic source sampling with temperature-based rebalancing.

    Sampling probability for dataset i:
        p_i ∝ n_i^α × w_i

    Where n_i = dataset size, w_i = user importance weight, α = temperature.
        α=1.0: proportional to size (large datasets dominate)
        α=0.5: square-root rebalancing (balanced, recommended default)
        α=0.0: ignore size, use weights only
    """

    def __init__(self, datasets_with_weights, alpha=0.5):
        self.datasets = []
        self.raw_weights = []
        self.weights = []
        for ds, w in datasets_with_weights:
            self.datasets.append(ds)
            self.raw_weights.append(w)
        self.alpha = alpha
        self._epoch_plan = []
        self._len = 0
        self.set_epoch(0)

    def __len__(self):
        return self._len

    def set_epoch(self, epoch):
        rng = random.Random(1337 + int(epoch))
        per_dataset_orders = []
        for ds in self.datasets:
            if hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)
            order = list(range(len(ds)))
            rng.shuffle(order)
            per_dataset_orders.append(order)

        remaining = [len(order) for order in per_dataset_orders]
        self._len = sum(remaining)
        self._epoch_plan = []
        unnorm_all = [(n**self.alpha) * w for n, w in zip(remaining, self.raw_weights)]
        total_all = sum(unnorm_all)
        if total_all > 0:
            self.weights = [u / total_all for u in unnorm_all]
        else:
            self.weights = [0.0 for _ in self.raw_weights]

        while True:
            available = [i for i, n in enumerate(remaining) if n > 0]
            if not available:
                break
            unnorm = [
                (remaining[i] ** self.alpha) * self.raw_weights[i] for i in available
            ]
            total = sum(unnorm)
            pick = rng.random() * total
            cum = 0.0
            chosen = available[-1]
            for ds_idx, weight in zip(available, unnorm):
                cum += weight
                if pick <= cum:
                    chosen = ds_idx
                    break
            local_idx = per_dataset_orders[chosen].pop()
            remaining[chosen] -= 1
            self._epoch_plan.append((chosen, local_idx))

    def __getitem__(self, idx):
        ds_idx, local_idx = self._epoch_plan[idx]
        return self.datasets[ds_idx][local_idx]


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_datasets(args, rank=0):
    """Build train/val datasets based on args flags. Returns (train_ds, val_datasets dict)."""
    is_main = rank == 0
    train_parts = []
    val_datasets = {}
    sphere_front_only = getattr(args, "front_only", False)
    max_gt_slots = getattr(args, "max_gt_slots", None)
    if max_gt_slots is not None:
        max_gt_slots = int(max_gt_slots)
    if max_gt_slots is not None and max_gt_slots < args.n_slots:
        raise ValueError("--max_gt_slots must be >= --n_slots")
    rir_max_slots = max_gt_slots or args.n_slots

    # --- CrossModal AV ---
    if args.use_av:
        av_train = CrossModalAVDataset(
            args.data_dir,
            feat_dir=getattr(args, "data_feat_dir", None),
            json_dir=getattr(args, "data_json_dir", None),
            split="train",
            max_slots=max_gt_slots,
            use_flip=bool(getattr(args, "flipaug", 1)),
        )
        av_val = CrossModalAVDataset(
            args.data_dir,
            feat_dir=getattr(args, "data_feat_dir", None),
            json_dir=getattr(args, "data_json_dir", None),
            split="val",
            max_slots=max_gt_slots,
            use_flip=False,
        )
        train_parts.append(
            (TaggedDatasetWrapper(av_train, "av", "av (binaural)"), args.w_ds_av)
        )
        val_datasets["av"] = av_val
        if is_main:
            print(f"[AV] binaural train={len(av_train)} val={len(av_val)}")
        if args.sphere360_dir:
            sphere_av_weight = (
                args.w_ds_sphere_av
                if getattr(args, "w_ds_sphere_av", None) is not None
                else args.w_ds_av
            )
            s_feat = args.sphere360_feat_dir or _default_sphere_feat_dir(
                args.sphere360_dir
            )
            s_train = CrossModalSphere360Dataset(
                args.sphere360_dir,
                s_feat,
                split="train",
                max_slots=max_gt_slots,
                use_flip=False,
                include_modalities={"audio_visual", "audio_only", "visual_only"},
                front_only=sphere_front_only,
            )
            s_val = CrossModalSphere360Dataset(
                args.sphere360_dir,
                s_feat,
                split="val",
                max_slots=max_gt_slots,
                use_flip=False,
                include_modalities={"audio_visual"},
                front_only=sphere_front_only,
            )
            train_parts.append(
                (
                    TaggedDatasetWrapper(s_train, "av", "av (sphere360)"),
                    sphere_av_weight,
                )
            )
            val_datasets["av_sphere"] = s_val
            if is_main:
                print(f"[AV] sphere360 train={len(s_train)} val={len(s_val)}")

    # --- Audio (RIR + AudioCaps + optional binaural/sphere audio) ---
    if args.use_audio:
        if args.rir_dir and args.vggsound_dir:
            rir_train = RIRMultiSourceDataset(
                split="train",
                rir_dir=args.rir_dir,
                vggsound_dir=args.vggsound_dir,
                max_slots=rir_max_slots,
                random_category=True,
                random_category_prob=1.0,
            )
            train_parts.append(
                (TaggedDatasetWrapper(rir_train, "rir", "rir"), args.w_ds_audio)
            )
            rir_val_gen = RIRMultiSourceDataset(
                split="test",
                rir_dir=args.rir_dir,
                vggsound_dir=args.vggsound_dir,
                max_slots=rir_max_slots,
                flip_augment=False,
            )
            rir_val = CachedRIRValDataset(
                Path(args.rir_dir) / "rir_val_1000.pt", rir_val_gen, n_samples=1000
            )
            val_datasets["rir"] = rir_val
            if is_main:
                print(f"[Audio] RIR train={len(rir_train)} val={len(rir_val)}")
        if args.audiocaps_dir:
            cache_dir = Path(args.audiocaps_dir) / "text_embeddings"
            ac_tc = cache_dir / "train_text_embs.pt"
            if ac_tc.exists():
                ac_train = AudioCapsCachedDataset(
                    str(ac_tc),
                    deduplicate=False,
                    unique_audio_per_epoch=True,
                    is_train=True,
                )
                ac_val = AudioCapsCachedDataset(
                    str(cache_dir / "val_text_embs.pt"),
                    deduplicate=True,
                    is_train=False,
                )
                train_parts.append(
                    (
                        TaggedDatasetWrapper(ac_train, "audiocaps", "audiocaps"),
                        args.w_ds_audio,
                    )
                )
                val_datasets["audiocaps"] = ac_val
                if is_main:
                    print(f"[Audio] AudioCaps train={len(ac_train)} val={len(ac_val)}")

        # In audio_only mode, optionally include binaural/sphere audio
        # (extract only the audio portion from AV datasets, tag as "rir")
        if not args.use_av and args.data_dir:
            binaural_train = CrossModalAVDataset(
                args.data_dir,
                feat_dir=getattr(args, "data_feat_dir", None),
                json_dir=getattr(args, "data_json_dir", None),
                split="train",
                max_slots=max_gt_slots,
                use_flip=bool(getattr(args, "flipaug", 1)),
            )
            binaural_val = CrossModalAVDataset(
                args.data_dir,
                feat_dir=getattr(args, "data_feat_dir", None),
                json_dir=getattr(args, "data_json_dir", None),
                split="val",
                max_slots=max_gt_slots,
                use_flip=False,
            )
            train_parts.append(
                (
                    TaggedDatasetWrapper(
                        AudioOnlyAVWrapper(binaural_train),
                        "binaural",
                        "binaural audio (data_2sample)",
                    ),
                    args.w_ds_audio,
                )
            )
            val_datasets["av"] = binaural_val
            if is_main:
                print(
                    f"[Audio] binaural (data_2sample) train={len(binaural_train)} "
                    f"val={len(binaural_val)}"
                )

        if not args.use_av and args.sphere360_dir:
            s_feat = args.sphere360_feat_dir or _default_sphere_feat_dir(
                args.sphere360_dir
            )
            sphere_train = CrossModalSphere360Dataset(
                args.sphere360_dir,
                s_feat,
                split="train",
                max_slots=max_gt_slots,
                use_flip=False,
                include_modalities={"audio_visual"},
                front_only=sphere_front_only,
            )
            sphere_val = CrossModalSphere360Dataset(
                args.sphere360_dir,
                s_feat,
                split="val",
                max_slots=max_gt_slots,
                use_flip=False,
                include_modalities={"audio_visual"},
                front_only=sphere_front_only,
            )
            train_parts.append(
                (
                    TaggedDatasetWrapper(
                        AudioOnlyAVWrapper(sphere_train),
                        "sphere",
                        "sphere360 audio",
                    ),
                    args.w_ds_audio,
                )
            )
            val_datasets["av_sphere"] = sphere_val
            if is_main:
                print(
                    f"[Audio] sphere360 audio train={len(sphere_train)} "
                    f"val={len(sphere_val)}"
                )

    # --- Visual only ---
    if args.use_visual:
        # In joint mode, AV datasets already provide visual supervision.
        # Only add separate visual-only copies when AV is disabled.
        if not args.use_av and args.data_dir:
            vis_train = Data2SampleVisualDataset(
                args.data_dir,
                feat_dir=getattr(args, "data_feat_dir", None),
                json_dir=getattr(args, "data_json_dir", None),
                split="train",
                max_slots=max_gt_slots,
                use_flip=True,
            )
            vis_val = Data2SampleVisualDataset(
                args.data_dir,
                feat_dir=getattr(args, "data_feat_dir", None),
                json_dir=getattr(args, "data_json_dir", None),
                split="val",
                max_slots=max_gt_slots,
                use_flip=False,
            )
            train_parts.append(
                (
                    TaggedDatasetWrapper(vis_train, "visual", "visual (binaural)"),
                    args.w_ds_visual,
                )
            )
            val_datasets["visual"] = vis_val
            if is_main:
                print(f"[Visual] binaural train={len(vis_train)} val={len(vis_val)}")

        if not args.use_av and args.sphere360_dir:
            s_feat = args.sphere360_feat_dir or _default_sphere_feat_dir(
                args.sphere360_dir
            )
            sphere_vis_train = CrossModalSphere360Dataset(
                args.sphere360_dir,
                s_feat,
                split="train",
                max_slots=max_gt_slots,
                use_flip=False,
                include_modalities={"audio_visual"},
                front_only=sphere_front_only,
            )
            sphere_vis_val = CrossModalSphere360Dataset(
                args.sphere360_dir,
                s_feat,
                split="val",
                max_slots=max_gt_slots,
                use_flip=False,
                include_modalities={"audio_visual"},
                front_only=sphere_front_only,
            )
            train_parts.append(
                (
                    TaggedDatasetWrapper(
                        VisualOnlyAVWrapper(sphere_vis_train),
                        "visual",
                        "visual (sphere360)",
                    ),
                    args.w_ds_visual,
                )
            )
            val_datasets["visual_sphere"] = sphere_vis_val
            if is_main:
                print(
                    f"[Visual] sphere360 train={len(sphere_vis_train)} "
                    f"val={len(sphere_vis_val)}"
                )

        # Optional: COCO data (concatenated with data_2sample)
        coco_dir = getattr(args, "coco_dir", None)
        if (
            coco_dir
            and Path(coco_dir).exists()
            and (Path(coco_dir) / "train.json").exists()
        ):
            coco_train = Data2SampleVisualDataset(
                coco_dir,
                split="train",
                max_slots=max_gt_slots,
                use_flip=True,
                coco_unique_tags=getattr(args, "coco_unique_tags", False),
            )
            coco_val = Data2SampleVisualDataset(
                coco_dir,
                split="val",
                max_slots=max_gt_slots,
                use_flip=False,
                coco_unique_tags=getattr(args, "coco_unique_tags", False),
            )
            train_parts.append(
                (
                    TaggedDatasetWrapper(coco_train, "visual", "visual (coco)"),
                    args.w_ds_visual,
                )
            )
            val_datasets["coco"] = coco_val
            if is_main:
                n_reliable = sum(
                    1 for c in coco_train.clips if c.get("dist_reliable", True)
                )
                n_unreliable = len(coco_train) - n_reliable
                print(
                    f"[COCO] train={len(coco_train)} val={len(coco_val)}, "
                    f"dist_reliable: {n_reliable}/{len(coco_train)} reliable, "
                    f"{n_unreliable}/{len(coco_train)} unreliable (dist loss skipped)"
                )

    # --- Text clause ---
    if args.use_text and getattr(args, "scene_dir", None):
        all_scenes = load_all_jsonl(args.scene_dir)
        clean, _ = filter_clean_clause_scenes(all_scenes)
        random.seed(42)
        random.shuffle(clean)
        n_val = max(1, int(len(clean) * 0.05))
        txt_train = Scene1MClauseDataset(
            clean[n_val:], max_slots=max_gt_slots, is_train=True
        )
        txt_val = Scene1MClauseDataset(
            clean[:n_val], max_slots=max_gt_slots, is_train=False
        )
        train_parts.append(
            (TaggedDatasetWrapper(txt_train, "text", "text (scene_1m)"), args.w_ds_text)
        )
        val_datasets["text"] = txt_val
        if is_main:
            print(f"[Text] train={len(txt_train)} val={len(txt_val)}")

    assert (
        train_parts
    ), "No datasets enabled! Use --use_av / --use_audio / --use_visual / --use_text"
    alpha = getattr(args, "sampling_alpha", 0.5)
    train_ds = MixedSourceDataset(train_parts, alpha=alpha)

    # --- Clean summary ---
    if is_main:
        print("\n" + "=" * 60)
        print(f"  Dataset Summary (α={alpha})")
        print("=" * 60)
        print(f"  {'Source':<22s} {'Train':>10s} {'Weight':>8s} {'Sample%':>8s}")
        print(f"  {'-'*22} {'-'*10} {'-'*8} {'-'*8}")
        for i, (ds_wrapper, w) in enumerate(train_parts):
            name = getattr(ds_wrapper, "_display_name", ds_wrapper.source_tag)
            n = len(ds_wrapper)
            prob = train_ds.weights[i]
            print(f"  {name:<22s} {n:>10,d} {w:>8.2f} {prob*100:>7.1f}%")
        print(f"  {'-'*22} {'-'*10} {'-'*8} {'-'*8}")
        print(f"  {'TOTAL (per epoch)':<22s} {len(train_ds):>10,d}")
        print()
        print(f"  {'Val Set':<22s} {'Samples':>10s}")
        print(f"  {'-'*22} {'-'*10}")
        for name, ds in val_datasets.items():
            print(f"  {name:<22s} {len(ds):>10,d}")
        print(f"  {'-'*22} {'-'*10}")
        print(
            f"  {'TOTAL val':<22s} {sum(len(d) for d in val_datasets.values()):>10,d}"
        )
        print("=" * 60 + "\n")

    return train_ds, val_datasets
