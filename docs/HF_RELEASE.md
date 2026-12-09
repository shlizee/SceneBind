# Hugging Face release layout

The code checkout holds the export scripts. Build Hub payloads in a separate
directory. The prerelease destinations are the private model repo
`uwneuroai/SceneBind`, dataset repo `uwneuroai/SceneBind-data`, and
personal ZeroGPU Space `lasiafei/SceneBind-Demo`. The
dataset card follows [SAVVY-Bench](https://huggingface.co/datasets/uwneuroai/SAVVY-Bench)
and uses clear split files and source access instructions.

| Staged folder | Contents |
| --- | --- |
| `model/` | Four SceneBind-only checkpoint variants, per-variant config, model card and checksums |
| `dataset/` | Binaural and Sphere360 split metadata and download tables, AudioCaps and COCO train/val metadata, frozen benchmark query/pool mappings, data card and checksums |
| `space/` | The Gradio app and runtime updated to load the staged checkpoints |

The dataset stage includes 1,066 Binaural test clips, 97 Sphere360 test
clips and 103 frozen Sphere360 hard queries. The Binaural train split has
38,430 rows selected by replaying the historical loader against the verified
GPFS annotations. The reconstructed train, validation and test frame indices and the
Sphere360 target view metadata are under `dataset/reconstruction/`. The
1,048-row Binaural validation export uses the local annotation mirror. Original media
comes from dataset providers and is processed locally.

## Build the payloads

Run from the checkout root. All paths refer to local directories or files.

```bash
python -m scripts.export_checkpoints \
  --source local/original-checkpoints --output ../scenebind-hub/model \
  --m2d-source local/m2d \
  --m2d-weights local/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth

python -m scripts.export_hub_data \
  --benchmark local/benchmark_data --audiocaps local/AudioCaps/text_embeddings \
  --coco local/MSCOCO/data --output ../scenebind-hub/dataset

python -m demo.package_space ../scenebind-hub/space
```

The checkpoint script compares the frozen M2D tensors against the explicit
base, removes those upstream tensors and historical unused recurrent
parameters, keeps inference state only, and validates strict loading for
each bundle. Base weights and upstream source remain separate under their
own terms. To add the handoff metadata after generating the dataset stage,
use the following command with the two verified test crosswalks. The script takes the
archived training manifests, existing media and feature indices, and the
validated test crosswalks. It verifies the historical training source and
updates the dataset card and checksums.

```bash
python -m scripts.add_handoff_to_dataset \
  --dataset ../scenebind-hub/dataset --train local/archive/train.json \
  --binaural-media local/binaural --features local/binaural-features \
  --filters local/binaural-filters --merged local/frame-selection/training_data_merged.json \
  --test-frames data/release/reconstruction/binaural_test_frame_indices.jsonl \
  --sphere-views data/release/reconstruction/sphere360_test_view_targets.jsonl
```

## Compile the downloadable split files

The checked source revision for upstream parent keys can be downloaded with
the following command.

```bash
hf download omniaudio/Sphere360 dataset/split/train.txt --type dataset \
  --revision 2814ee31f04c6f53b3a48f2764e1e7587c5a10cf --local-dir local/upstream
```

After building the base dataset and handoff stage above, rebuild the checked
release from archived annotations and the matching local feature/media indices.
Supply a new output directory. Compare its `source_manifest.json` with the
copy in `data/release/`. To assemble the Hub dataset from the checked-in release,
only the last command is needed once the base Hub stage exists.

```bash
python -m scripts.build_source_release \
  --binaural-train local/archive/train.json --binaural-val local/mirror/val.json \
  --binaural-test local/frozen/binaural.json --sphere360-test local/frozen/sphere360.json \
  --sphere360-aux local/sphere360 --binaural-media local/binaural \
  --features local/binaural-features --filters local/binaural-filters \
  --merged local/frame-selection/training_data_merged.json \
  --upstream-train local/upstream/dataset/split/train.txt \
  --hub-stage ../scenebind-hub/dataset --output local/rebuilt-release
python -m scripts.stage_source_release --data data --hub-stage ../scenebind-hub/dataset
```

The [source guide](../data/SOURCES.md) covers the annotated auxiliary
Sphere360 splits, Binaural validation provenance and local media reconstruction.

## Hub staging and download

Confirm the destinations, weight license, and annotation sharing terms
before publishing the staged folders. Add the approved license metadata to
each repo card. Use the matching repository type for each payload.

```bash
hf upload uwneuroai/SceneBind ../scenebind-hub/model --type model --private
hf upload uwneuroai/SceneBind-data ../scenebind-hub/dataset --type dataset --private
hf upload lasiafei/SceneBind-Demo ../scenebind-hub/space --type space --private
```

After publication, pin the Hub revisions when downloading a checkpoint or
the manifests. Use the updated SceneBind runtime and the separately
obtained M2D assets described in the [demo settings](../demo/README.md).

```bash
hf download uwneuroai/SceneBind --revision MODEL_COMMIT --include 'ground/*' --local-dir local/models
hf download uwneuroai/SceneBind-data --type dataset --revision DATA_COMMIT --local-dir local/annotations
```

[Hub model cards](https://huggingface.co/docs/hub/model-cards) ·
[Hub dataset cards](https://huggingface.co/docs/hub/datasets-cards)
