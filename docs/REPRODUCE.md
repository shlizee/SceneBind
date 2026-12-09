# Reproduce the SceneBind evaluations

Run the commands from the SceneBind GitHub checkout. The reference runs
used prepared media, Python 3.12.13, and an NVIDIA RTX PRO 6000 Blackwell
with driver 570.207. The CUDA 12.8 PyTorch wheels and Python dependency
versions are pinned below. Use FFmpeg 6.1.1 with ffprobe for media preparation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0+cu128 torchaudio==2.11.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c configs/benchmark-requirements.txt -e '.[models]' huggingface-hub
hf auth login
# Use --m2d only for use authorized under NTT's evaluation license.
python third_party/fetch.py --siglip2 --m2d --output-dir local
hf download uwneuroai/SceneBind --revision 785f1db1e61a84323ab4c4c3605c1f8282071f9a \
  --include 'ground_50slot/*' --include 'retrieval_ft_50slot/*' --local-dir local/checkpoints
hf download uwneuroai/SceneBind-data --type dataset \
  --revision 032ebb9b1ab24ce45e1f83000f7167d7334ab9a4 --local-dir local/annotations
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

Both encoders use the pinned upstream SigLIP2 snapshot. The runtime applies
the WebLI image transform and SigLIP2 text canonicalization when loading it
locally. Use the same prepared files and runtime for repeat measurements.
GPU kernels and regenerated media can affect individual rankings.

## Binaural Table 1 and Sphere360 Table 6

Place the authorized prepared Binaural pairs in `local/binaural-pairs`,
the Sphere360 base renders in `local/sphere360-base-renders`, and the
Sphere360 test augmentations in `local/sphere360-test-renders`. Each root
contains `Audio/` and `Image/` directories. Use the
[source guide](../data/SOURCES.md) to prepare Binaural pairs from authorized
original streams or to locate the Sphere360 parent windows. Table 6 uses
the prepared Sphere360 stereo renders and perspective frames. The source
download workflow yields panoramas and ambisonic audio for rendering.

```bash
python local/annotations/reproduce.py index binaural test \
  --media-root local/binaural-pairs --output local/media-maps
python local/annotations/reproduce.py index sphere360 test \
  --media-root local/sphere360-base-renders --media-root local/sphere360-test-renders \
  --output local/media-maps
python -m scripts.reproduce_paper --dataset local/annotations --validate-only
python -m scripts.reproduce_paper --dataset local/annotations --device cuda \
  --binaural-media local/media-maps/binaural_test_index.json \
  --sphere360-media local/media-maps/sphere360_test_index.json \
  --output local/results/paper-retrieval.json
```

Use `--benchmark table1` or `--benchmark sphere360` to run one table.
The maps use `sample_id` for Binaural and `view_id` for Sphere360.
Each entry has an `audio` path and an `image` path. Paths can be relative
to the map file. A Binaural preparation map from the source guide can
also serve as `--binaural-media`.

Table 1 uses Retrieval FT with 50 slots. The runner keeps the last
annotation row per eligible Binaural clip, scores 815 audiovisual pairs,
318 audio–text queries over 922 candidates, and 737 vision–text queries
over 1,020 candidates. It uses Hungarian matching for AV and weighted-max
slot matching for text, with global-score fusion and a 50-candidate
shortlist. Spatial retrieval uses the semantic event text and pools with
one candidate per represented spatial bin in each semantic cluster.
The validator reports 745 audio and 782 visual spatial queries.

Table 6 uses Ground with 50 slots. It scores 103 frozen hard-pool queries
over 4,174 distinct rendered views using slot scores. AV uses Hungarian
matching and the text directions use weighted-mean matching.

## Ego-AV-Loc Table 7

For the reference run, place your prepared test files in
`local/ego-av/prepared` and the matching JSONL at `local/ego-av/test.jsonl`.
Each row provides `bbox` as a list of normalized left, top, right and
bottom coordinates and `relative_audio32_path` and `relative_frame_path`
relative to the prepared root. The reference manifest contains 8,014 frames.

```bash
python -m scripts.reproduce_ego_av --device cuda \
  --prepared-manifest local/ego-av/test.jsonl --prepared-root local/ego-av/prepared \
  --output local/results/ego-av
```

To prepare and evaluate from original videos, obtain authorized
[EPIC-KITCHENS-100](https://epic-kitchens.github.io/2023) files first. The
runner fetches the pinned Ego-AV-Loc bounding boxes and EPIC test
timestamps. Use `--limit 5` for a smoke test in a separate output folder.

```bash
python -m scripts.reproduce_ego_av --device cuda --epic-root local/epic-kitchens \
  --output local/results/ego-av-from-originals
```

The runner uses Ground with 50 slots, the full aligned stereo segment, and
456 × 256 evaluation masks. It writes `metrics.json` and an IoU for each
frame in `frames.jsonl`. The scores below use the prepared-input command.

## Reference results

The commands report fractions. This table gives percentages for the
prepared-media runs and the corresponding [paper tables](https://arxiv.org/html/2607.15265v1).
The spatial average is the mean of spatial hard R@1 and spatial mAP.

| Metric | Reproduced | Paper |
| --- | ---: | ---: |
| Binaural A↔V R@1 | 21.66 | 21.8 |
| Binaural A↔T R@1 | 17.14 | 17.0 |
| Binaural V↔T R@1 | 65.54 | 65.3 |
| Binaural scene average R@1 | **34.78** | 34.7 |
| Binaural spatial hard R@1 | **29.20** | 28.9 |
| Binaural spatial mAP | **48.06** | 48.0 |
| Binaural spatial average | **38.63** | 38.4 |
| Sphere360 hard-pool average R@1 | **28.96** | 29.3 |
| Ego-AV-Loc cIoU@0.2 | 52.73 | 52.65 |
| Ego-AV-Loc cIoU@0.3 | 33.78 | 33.73 |
| Ego-AV-Loc cIoU@0.4 | 19.47 | 19.47 |
| Ego-AV-Loc AUC | **24.41** | 24.39 |
