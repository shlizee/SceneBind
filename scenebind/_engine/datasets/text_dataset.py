#!/usr/bin/env python3
"""Scene-1M per-clause text dataset. Copied from text_detr_pretrain_scene_clause.py."""

import json
import random
from glob import glob
from pathlib import Path

import torch
from torch.utils.data import Dataset


def clause_contains_target(clause, target):
    clause_lower = clause.lower().strip()
    target_lower = target.lower().strip()
    if target_lower in clause_lower:
        return True
    target_words = set(target_lower.split())
    clause_words = set(clause_lower.split())
    stop = {"a", "an", "the", "of", "in", "on", "at", "to", "is", "are", "and", "with"}
    target_content = target_words - stop
    if not target_content:
        target_content = target_words
    overlap = target_content & clause_words
    return len(target_content) > 0 and len(overlap) / len(target_content) >= 0.6


def load_all_jsonl(data_dir):
    data_dir = Path(data_dir)
    jsonl_files = sorted(glob(str(data_dir / "*.jsonl")))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in {data_dir}")
    scenes = []
    for fp in jsonl_files:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if line:
                    scenes.append(json.loads(line))
    print(
        f"Loaded {len(scenes)} scenes from {len(jsonl_files)} JSONL files in {data_dir}"
    )
    return scenes


def filter_clean_clause_scenes(all_scenes):
    clean, skipped = [], 0
    for scene in all_scenes:
        objects = scene.get("objects", [])
        sentences = scene.get("sentences", [])
        n_obj = len(objects)
        if n_obj == 0 or len(sentences) == 0:
            skipped += 1
            continue
        best_si = None
        for si in reversed(range(len(sentences))):
            s = sentences[si]
            if s.count(";") == n_obj - 1:
                clauses = [c.strip() for c in s.split(";")]
                if len(clauses) == n_obj:
                    targets = [obj["semantic_target"] for obj in objects]
                    if all(
                        clause_contains_target(c, t) for c, t in zip(clauses, targets)
                    ):
                        best_si = si
                        break
        if best_si is None:
            if n_obj == 1:
                clean.append(
                    {
                        "scene_id": scene["scene_id"],
                        "objects": objects,
                        "clauses": [sentences[0]],
                        "all_sentences": sentences,
                    }
                )
            else:
                skipped += 1
            continue
        clauses = [c.strip() for c in sentences[best_si].split(";")]
        clean.append(
            {
                "scene_id": scene["scene_id"],
                "objects": objects,
                "clauses": clauses,
                "all_sentences": sentences,
            }
        )
    return clean, skipped


class Scene1MClauseDataset(Dataset):
    def __init__(self, clean_scenes, max_slots=10, is_train=True):
        self.max_slots = max_slots
        self.is_train = is_train
        self.embed_dim = 1152
        self.scenes = []
        for cs in clean_scenes:
            objects = cs["objects"]
            clauses = cs["clauses"]
            if len(objects) != len(clauses):
                continue
            self.scenes.append(
                {
                    "scene_id": cs["scene_id"],
                    "clauses": clauses,
                    "objects": [
                        {
                            "semantic_target": obj["semantic_target"],
                            "clause": clauses[i] if i < len(clauses) else "",
                            "azi_class": obj["azimuth_class"],
                            "elev_class": obj["elevation_class"],
                            "dist_class": obj["distance_class"],
                        }
                        for i, obj in enumerate(objects)
                    ],
                }
            )
        if self.max_slots is None:
            self.max_slots = max(
                [len(scene["objects"]) for scene in self.scenes],
                default=1,
            )
        split_name = "train" if is_train else "val"
        print(
            f"Scene1MClauseDataset [{split_name}]: {len(self.scenes)} scenes, "
            f"max_slots={self.max_slots}"
        )

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        scene = self.scenes[idx]
        objects = list(scene["objects"])
        if self.is_train and len(objects) > 1:
            max_keep = min(len(objects), self.max_slots)
            n_keep = random.randint(max(1, int(max_keep * 0.5)), max_keep)
            objects = random.sample(objects, n_keep)
        n_events = min(len(objects), self.max_slots)
        if self.is_train:
            random.shuffle(objects)
        objects = objects[:n_events]

        clause_texts = [""] * self.max_slots
        target_texts = [""] * self.max_slots
        source_mask = torch.zeros(self.max_slots, dtype=torch.bool)
        azi_labels = torch.zeros(self.max_slots, dtype=torch.long)
        elev_labels = torch.zeros(self.max_slots, dtype=torch.long)
        dist_labels = torch.zeros(self.max_slots, dtype=torch.long)

        for i in range(n_events):
            obj = objects[i]
            clause_texts[i] = obj["clause"]
            target_texts[i] = obj["semantic_target"]
            source_mask[i] = True
            azi_labels[i] = obj["azi_class"]
            elev_labels[i] = obj["elev_class"]
            dist_labels[i] = obj["dist_class"]

        return {
            "clause_texts": clause_texts,
            "target_texts": target_texts,
            "source_mask": source_mask,
            "azi_labels": azi_labels,
            "elev_labels": elev_labels,
            "dist_labels": dist_labels,
            "n_events": torch.tensor(n_events),
        }


def clause_collate_fn(batch):
    return {
        "clause_texts": [s["clause_texts"] for s in batch],
        "target_texts": [s["target_texts"] for s in batch],
        "source_mask": torch.stack([s["source_mask"] for s in batch]),
        "azi_labels": torch.stack([s["azi_labels"] for s in batch]),
        "elev_labels": torch.stack([s["elev_labels"] for s in batch]),
        "dist_labels": torch.stack([s["dist_labels"] for s in batch]),
        "n_events": torch.stack([s["n_events"] for s in batch]),
    }
