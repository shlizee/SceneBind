# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Command-line entry points for dataset preparation, training, and evaluation."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory

from .api import SceneBind
from .datasets import DATASETS, SPLITS, load_manifest
from .evaluation import RetrievalQuery, encode_cohort, evaluate_grounding, evaluate_retrieval
from .export import audiocaps_rows, coco_rows
from .prepare import prepare_sample
from .training import TrainingInputs, train, training_command
from .types import SpatialQuery


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(value, output=None):
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        print(text, end="")
    else:
        Path(output).write_text(text, encoding="utf-8")


def _train(args):
    inputs = TrainingInputs(**_read_json(args.config))
    stages = (1, 2) if args.stage == "both" else (int(args.stage),)
    options = dict(n_slots=args.slots, devices=args.devices, workers=args.workers,
                   stage1_checkpoint=args.stage1_checkpoint)
    if args.dry_run:
        for stage in stages:
            print(shlex.join(training_command(inputs, stage=stage, **options)))
        return
    _write_json({stage: str(path) for stage, path in train(inputs, stages=stages, **options).items()})


def _prepare(args):
    sources = _read_json(args.sources)
    frame_rows = {}
    if args.frame_indices:
        with Path(args.frame_indices).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                identifier = row["sample_id"]
                if identifier in frame_rows:
                    raise ValueError(f"Duplicate frame record for {identifier}")
                frame_rows[identifier] = row
    result = {}
    for sample in load_manifest(args.manifest, split=args.split, dataset=args.dataset):
        key = hashlib.sha256(sample.sample_id.encode("utf-8")).hexdigest()
        output = Path(args.output_dir) / sample.dataset / sample.split / key
        frame = frame_rows.get(sample.sample_id)
        if frame and (frame["audio_start"] != sample.start or frame["audio_end"] != sample.end
                      or frame["frame_fps"] != 3):
            raise ValueError(f"Frame record does not match the window for {sample.sample_id}")
        if frame:
            files = prepare_sample(sample, sources[sample.source_id], output,
                                   frame_index=frame["frame_index"])
        else:
            files = prepare_sample(sample, sources[sample.source_id], output)
        result[sample.sample_id] = {key: str(value.resolve()) for key, value in files.items()}
    _write_json(result, args.media_map)


def _validate(args):
    counts = {}
    for sample in load_manifest(args.manifest, split=args.split, dataset=args.dataset):
        key = f"{sample.dataset}/{sample.split}"
        counts[key] = counts.get(key, 0) + 1
    _write_json(counts)


def _export(args):
    rows = audiocaps_rows if args.dataset == "audiocaps" else coco_rows
    target = Path(args.output)
    with TemporaryDirectory(dir=target.parent) as work:
        staged = Path(work) / "manifest.jsonl"
        with staged.open("w", encoding="utf-8") as out:
            for row in rows(args.input, split=args.split):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        target.hardlink_to(staged)


def _test(args):
    if args.task in ("retrieval", "spatial") and args.query_pools is None:
        raise ValueError("--query-pools is required for retrieval")
    if args.task == "grounding" and args.target_modality == "text":
        raise ValueError("Grounding evaluation requires an audio or image target")
    samples = list(load_manifest(args.manifest, split=args.split, dataset=args.dataset))
    if not samples:
        raise ValueError("The selected test cohort is empty")
    media = _read_json(args.media_map)
    model = SceneBind.from_checkpoint(
        args.checkpoint, m2d_source=args.m2d_source, m2d_weights=args.m2d_weights,
        siglip_snapshot=args.siglip_snapshot, device=args.device,
    )
    if args.task == "grounding":
        candidates = encode_cohort(model, samples, media, args.target_modality)
        result = evaluate_grounding(model, samples, candidates, modality=args.target_modality)
    else:
        pools = []
        for row in _read_json(args.query_pools):
            spatial = SpatialQuery(**row["spatial"]) if args.task == "spatial" else None
            pools.append(RetrievalQuery(
                row["query_id"], tuple(row["candidate_ids"]), tuple(row["positive_ids"]), spatial
            ))
        by_id = {sample.sample_id: sample for sample in samples}
        candidate_ids = dict.fromkeys(key for pool in pools for key in pool.candidate_ids)
        candidate_samples = [by_id[key] for key in candidate_ids]
        candidates = encode_cohort(
            model, candidate_samples, media, args.target_modality,
            text_for=args.query_modality if args.query_modality != "text" else None,
        )
        queries = {}
        if args.task == "retrieval":
            query_ids = dict.fromkeys(pool.query_id for pool in pools)
            queries = encode_cohort(
                model, [by_id[key] for key in query_ids], media, args.query_modality,
                text_for=args.target_modality if args.target_modality != "text" else None,
            )
        result = evaluate_retrieval(model, pools, queries, candidates)
    _write_json(result, args.output)


def _manifest_args(parser):
    parser.add_argument("manifest")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--dataset", choices=DATASETS)


def main(argv=None):
    parser = ArgumentParser(prog="scenebind")
    commands = parser.add_subparsers(required=True)

    validate = commands.add_parser("validate-data", help="Validate a JSONL manifest")
    _manifest_args(validate)
    validate.set_defaults(run=_validate)

    prepare = commands.add_parser("prepare", help="Prepare user-supplied local media")
    _manifest_args(prepare)
    prepare.add_argument("--sources", required=True, help="JSON map from source ID to local media path")
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--frame-indices", help="Historical Binaural frame crosswalk JSONL")
    prepare.add_argument("--media-map", required=True, help="Output JSON path for prepared media")
    prepare.set_defaults(run=_prepare)

    export = commands.add_parser("export-data", help="Export cleared Stage 1 metadata to JSONL")
    export.add_argument("dataset", choices=("audiocaps", "coco"))
    export.add_argument("split", choices=SPLITS)
    export.add_argument("input", help="Local AudioCaps text cache or SceneBind COCO JSON")
    export.add_argument("output")
    export.set_defaults(run=_export)

    train_parser = commands.add_parser("train", help="Run the two Stage 1/2 training phases")
    train_parser.add_argument("config", help="JSON object with TrainingInputs fields")
    train_parser.add_argument("--stage", choices=("1", "2", "both"), default="both")
    train_parser.add_argument("--slots", type=int, choices=(10, 50), default=50)
    train_parser.add_argument("--devices", type=int, default=8)
    train_parser.add_argument("--workers", type=int, default=8)
    train_parser.add_argument("--stage1-checkpoint")
    train_parser.add_argument("--dry-run", action="store_true")
    train_parser.set_defaults(run=_train)

    test = commands.add_parser("test", help="Evaluate a frozen test or validation cohort")
    _manifest_args(test)
    test.set_defaults(run=_test, split="test")
    test.add_argument("--task", choices=("retrieval", "spatial", "grounding"), required=True)
    test.add_argument("--query-modality", choices=("audio", "image", "text"), default="text")
    test.add_argument("--target-modality", choices=("audio", "image", "text"), required=True)
    test.add_argument("--query-pools", help="JSON list of ordered candidate and positive IDs")
    test.add_argument("--media-map", required=True)
    test.add_argument("--checkpoint", required=True)
    test.add_argument("--m2d-source", required=True)
    test.add_argument("--m2d-weights", required=True)
    test.add_argument("--siglip-snapshot", required=True)
    test.add_argument("--device", default="cpu")
    test.add_argument("--output")

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, KeyError, OSError, NotImplementedError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
