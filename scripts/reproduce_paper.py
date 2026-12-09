# Release and evaluation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Run SceneBind's published retrieval protocols on the frozen Hub cohorts."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from scenebind import SceneBind
from scenebind.datasets import load_manifest
from scenebind.evaluation import RetrievalQuery, encode_cohort
from scenebind.matching import active_slots
from scripts.paper_scoring import scene_recall
from third_party.fetch import M2D_BUNDLE, M2D_REVISION


SCENE_PREFIX = "scene_binaural_queryoverlap_top10flat_0426"
SCENE_DIRECTIONS = {
    "AV": ("audio", "image"), "AT": ("audio", "text"), "VT": ("image", "text"),
}
MODALITY_EVENTS = {
    "audio": ("audio_visual", "audio_only"), "image": ("audio_visual", "visual_only"),
}
SPATIAL_AXES = (("azimuth", 2), ("elevation", 1), ("distance", 1))


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def table_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [
            line.rstrip("\n").split("\t") for line in stream
            if line.strip() and not line.startswith("#")
        ]


def binaural_protocol(dataset):
    rows = list(load_manifest(dataset / "binaural/test.jsonl", dataset="binaural", split="test"))
    archive = dataset / "evaluation/binaural_legacy"
    allowed = {clip for (clip,) in table_rows(archive / f"{SCENE_PREFIX}_av_full_pool_clip_ids.txt")}
    last = {sample.legacy_clip_id: sample.sample_id for sample in rows}
    if missing := allowed - last.keys():
        raise ValueError(f"Missing Binaural clip IDs: {sorted(missing)}")
    samples = [sample for sample in rows if sample.legacy_clip_id in allowed
               and sample.sample_id == last[sample.legacy_clip_id]]
    ambiguous_av = sum(count > 1 for count in Counter(
        sample.legacy_clip_id for sample in rows if sample.legacy_clip_id in allowed
    ).values())

    av = tuple(sample.sample_id for sample in samples
               if any(event.modality == "audio_visual" for event in sample.events))
    pairs = {"AV": [RetrievalQuery(key, av, (key,)) for key in av]}
    objects, query_text = {}, {}
    for pair, modality in (("AT", "audio"), ("VT", "image")):
        events = {sample.sample_id: modality_events(sample, modality) for sample in samples}
        candidates = tuple(key for key, values in events.items() if values)
        pairs[pair] = [RetrievalQuery(key, candidates, (key,)) for key in candidates if len(events[key]) > 1]
        queries, texts = spatial_protocol(samples, events, modality)
        objects[modality] = queries
        query_text.update(texts)
    return samples, pairs, objects, ambiguous_av, query_text


def modality_events(sample, modality):
    return [event for kind in MODALITY_EVENTS[modality] for event in sample.events if event.modality == kind]


def spatial_protocol(samples, events, modality):
    by_cluster = defaultdict(dict)
    for sample in samples:
        for event in events[sample.sample_id]:
            if event.cluster_id is not None and event.spatial is not None:
                by_cluster[event.cluster_id].setdefault(sample.sample_id, set()).add((
                    event.spatial.azimuth, event.spatial.elevation, event.spatial.distance,
                ))

    pools = {}
    for cluster, by_sample in by_cluster.items():
        frequency = Counter(label for labels in by_sample.values() for label in labels)
        selected = {}
        # For each clip, select its rarest as-yet-unrepresented spatial bin.
        for key, labels in by_sample.items():
            available = labels - selected.keys()
            if available:
                label = min(available, key=lambda value: (frequency[value], value))
                selected[label] = key
        pools[cluster] = selected

    lower = 5 if modality == "audio" else 8
    direction = "t2a" if modality == "audio" else "t2v"
    queries, text = [], {}
    for sample in samples:
        for index, event in enumerate(events[sample.sample_id]):
            if event.spatial is None:
                continue
            label = (event.spatial.azimuth, event.spatial.elevation, event.spatial.distance)
            pool = pools.get(event.cluster_id, {})
            if lower <= len(pool) <= 20 and label in pool:
                key = f"{direction}::{sample.legacy_clip_id}::slot{index}"
                queries.append(RetrievalQuery(key, tuple(pool.values()), (pool[label],), event.spatial))
                text[key] = event.text
    return queries, text


def sphere_protocol(dataset):
    manifest = dataset / "sphere360/test.jsonl"
    samples = {s.sample_id: s for s in load_manifest(manifest, dataset="sphere360", split="test")}
    views = {}
    for row in json_lines(manifest):
        sample = samples[row["sample_id"]]
        events = {event.event_id: event for event in sample.events}
        for item in row["events"]:
            view_id = item["view_id"]
            if view_id in views:
                raise ValueError(f"Duplicate Sphere360 view {view_id}")
            # Each view represents one annotated object clause plus the parent caption.
            event = events[item["event_id"]]
            views[view_id] = replace(
                sample, sample_id=view_id, caption=sample.caption.strip() or event.text, events=(event,),
            )
    pools = []
    for row in json_lines(dataset / "evaluation/sphere360_hard_pools.jsonl"):
        query, candidates = row["query_view_id"], tuple(row["candidate_view_ids"])
        if len(set(candidates)) != len(candidates) or query not in candidates or not set(candidates) <= views.keys():
            raise ValueError(f"Invalid frozen Sphere360 pool {query}")
        pools.append(RetrievalQuery(query, candidates, (query,)))
    ids = dict.fromkeys(key for pool in pools for key in pool.candidate_ids)
    return [views[key] for key in ids], pools


def checked_media(path, ids):
    path = path.resolve(strict=True)
    original = json.loads(path.read_text(encoding="utf-8"))
    media = {}
    for key in ids:
        if key not in original:
            raise ValueError(f"{path.name} has no prepared media for {key}")
        media[key] = {}
        for modality in ("audio", "image"):
            value = Path(original[key][modality])
            value = value if value.is_absolute() else path.parent / value
            if not value.is_file():
                raise ValueError(f"{path.name} has no readable {modality} for {key}: {value}")
            media[key][modality] = value
    return media


def encode(model, samples, media, modality, *, text_for=None):
    desc = modality if text_for is None else f"text for {text_for}"
    if text_for is not None:
        samples = (replace(sample, events=tuple(modality_events(sample, text_for))) for sample in samples)
    return encode_cohort(model, tqdm(samples, desc=f"Encode {desc}"), media, modality, text_for=text_for)


def cross_modal(pools, media_scenes, text_scenes, *, fuse):
    result = {}
    for pair, (first, second) in SCENE_DIRECTIONS.items():
        if pair not in pools:
            continue
        x = media_scenes[first]
        y = text_scenes[first] if second == "text" else media_scenes[second]
        mode = "hungarian" if pair == "AV" else ("weighted_max" if fuse else "weighted_mean")
        options = {"fuse": fuse, "mode": mode, "slot_bonus": 0.05 if pair == "AV" else 0.5}
        result[pair] = {
            "queries_per_direction": len(pools[pair]),
            "mean_pool_size": mean(len(row.candidate_ids) for row in pools[pair]),
            "forward_r1": scene_recall(
                pools[pair], x, y, progress=lambda rows: tqdm(rows, desc=f"{first} → {second}"), **options,
            ),
            "reverse_r1": scene_recall(
                pools[pair], y, x, progress=lambda rows: tqdm(rows, desc=f"{second} → {first}"), **options,
            ),
        }
        result[pair]["r1"] = mean((result[pair]["forward_r1"], result[pair]["reverse_r1"]))
    return result


def spatial_metrics(model, samples, scenes, queries, query_text, modality):
    clip_ids = tuple(sample.sample_id for sample in samples)
    positives_by_clip = {
        sample.sample_id: {event.spatial for event in modality_events(sample, modality)}
        for sample in samples
    }
    slots = [[slot for _, slot in active_slots(scenes[key])] for key in clip_ids]
    lengths = torch.tensor([len(items) for items in slots])
    slot_owner = torch.repeat_interleave(torch.arange(len(clip_ids)), lengths)
    flat_slots = [slot for items in slots for slot in items]
    confidence = torch.tensor([slot.confidence for slot in flat_slots])
    embeddings = F.normalize(torch.stack([slot.semantic_embedding for slot in flat_slots]).float(), dim=1)
    probs = {
        axis: torch.stack([getattr(slot, axis) for slot in flat_slots]).float().softmax(dim=1)
        for axis, _ in SPATIAL_AXES
    }

    scores = {}
    offsets = [0, *lengths.cumsum(0).tolist()]
    clip_indexes = {key: index for index, key in enumerate(clip_ids)}
    hits, average_precision, full_pool_ap = [], [], []
    for row in tqdm(queries, desc=f"{modality} spatial"):
        target = row.spatial
        if target not in scores:
            per_slot = sum(weight * probs[axis][:, getattr(target, axis)] for axis, weight in SPATIAL_AXES)
            maximums = torch.full((len(clip_ids),), -1.0)
            maximums.scatter_reduce_(0, slot_owner, confidence * per_slot / 4, reduce="amax")
            scores[target] = per_slot, dict(zip(clip_ids, maximums.tolist()))
        per_slot, score = scores[target]
        query = F.normalize(model.encode_text(query_text[row.query_id]).global_embedding.float(), dim=0)
        hard = {}
        for key in row.candidate_ids:
            index = clip_indexes[key]
            start, end = offsets[index:index + 2]
            hard[key] = float(((embeddings[start:end] @ query) * per_slot[start:end]).max())
        ranking = [row.candidate_ids[i] for i in np.argsort(-np.asarray(list(hard.values()), dtype=np.float32))]
        hits.append(ranking[0] in row.positive_ids)
        average_precision.append(ap(ranking, set(row.positive_ids)))
        ranked = sorted(clip_ids, key=score.__getitem__, reverse=True)
        positives = {key for key in clip_ids if target in positives_by_clip[key]}
        positives.update(row.positive_ids)
        full_pool_ap.append(ap(ranked, positives))
    return {
        "queries": len(queries), "r1": mean(hits), "map": mean(average_precision),
        "full_pool_spatial_map": mean(full_pool_ap),
    }


def ap(ranking, positives):
    seen = 0
    precision_sum = 0.0
    for rank, key in enumerate(ranking, 1):
        if key in positives:
            seen += 1
            precision_sum += seen / rank
    return precision_sum / len(positives)


def model_from_args(args, checkpoint):
    m2d = args.dependencies / "m2d" / M2D_REVISION
    return SceneBind.from_checkpoint(
        args.checkpoints / checkpoint, m2d_source=m2d / "source",
        m2d_weights=m2d / M2D_BUNDLE / "checkpoint-30.pth",
        siglip_snapshot=args.dependencies / "siglip2", device=args.device,
    )


def run_binaural(args, protocol):
    samples, pools, object_pools, ambiguous, query_text = protocol
    media = checked_media(args.binaural_media, (sample.sample_id for sample in samples))
    model = model_from_args(args, "retrieval_ft_50slot")
    media_scenes = {m: encode(model, samples, media, m) for m in MODALITY_EVENTS}
    text_scenes = {m: encode(model, samples, media, "text", text_for=m) for m in MODALITY_EVENTS}
    scene = cross_modal(pools, media_scenes, text_scenes, fuse=True)

    spatial = {
        modality: spatial_metrics(model, samples, media_scenes[modality], queries, query_text, modality)
        for modality, queries in object_pools.items()
    }
    spatial_r1 = mean(row["r1"] for row in spatial.values())
    spatial_map = mean(row["map"] for row in spatial.values())
    return {
        "scene": scene, "scene_average_r1": mean(row["r1"] for row in scene.values()),
        "spatial": spatial, "spatial_r1": spatial_r1, "spatial_map": spatial_map,
        "spatial_average": mean((spatial_r1, spatial_map)),
        "av_legacy_ids_with_multiple_rows": ambiguous,
    }


def run_sphere(args, protocol):
    samples, pools = protocol
    media = checked_media(args.sphere360_media, (sample.sample_id for sample in samples))
    model = model_from_args(args, "ground_50slot")
    media_scenes = {m: encode(model, samples, media, m) for m in MODALITY_EVENTS}
    # The released hard pool associates every rendered view with one dominant clause.
    text = encode(model, samples, media, "text")
    scene = cross_modal(dict.fromkeys(SCENE_DIRECTIONS, pools), media_scenes,
                        dict.fromkeys(MODALITY_EVENTS, text), fuse=False)
    return {"scene": scene, "average_r1": mean(row["r1"] for row in scene.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Downloaded SceneBind-data repository.")
    parser.add_argument("--benchmark", choices=("all", "table1", "sphere360"), default="all")
    parser.add_argument("--checkpoints", type=Path, default=Path("local/checkpoints"))
    parser.add_argument("--dependencies", type=Path, default=Path("local"))
    parser.add_argument("--binaural-media", type=Path, help="Prepared audio/image JSON map keyed by sample_id.")
    parser.add_argument("--sphere360-media", type=Path, help="Rendered audio/image JSON map keyed by view_id.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="Validate the frozen index without running models.")
    args = parser.parse_args()
    result = {}
    if args.benchmark in ("all", "table1"):
        protocol = binaural_protocol(args.dataset)
        samples, pairs, objects, ambiguous, _ = protocol
        if not args.validate_only and not args.binaural_media:
            parser.error("Table 1 requires --binaural-media")
        result["table1"] = {
            "samples": len(samples), "scene_queries": {k: len(v) for k, v in pairs.items()},
            "scene_pool_sizes": {k: len(v[0].candidate_ids) for k, v in pairs.items()},
            "spatial_queries": {k: len(v) for k, v in objects.items()}, "av_ambiguous_ids": ambiguous,
        } if args.validate_only else run_binaural(args, protocol)
    if args.benchmark in ("all", "sphere360"):
        protocol = sphere_protocol(args.dataset)
        views, pools = protocol
        if not args.validate_only and not args.sphere360_media:
            parser.error("Sphere360 requires --sphere360-media")
        result["sphere360"] = {
            "queries": len(pools), "candidate_views": len(views),
            "mean_pool_size": mean(len(q.candidate_ids) for q in pools),
        } if args.validate_only else run_sphere(args, protocol)
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
