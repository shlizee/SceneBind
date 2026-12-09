# SceneBind data

SceneBind publishes cleared metadata and reconstruction code. Obtain source
media under the provider's terms and keep it local. The `prepare` command
starts from user-supplied source files.

| Dataset | Role | Source and local processing |
| --- | --- | --- |
| Binaural | Train, val, and test | Original YouTube IDs and source windows, a two-second stereo crop and one selected frame. Select the historical frame index listed in the source table. |
| Sphere360 | Zero-shot paper test | Frozen test windows, view targets, object annotations and query pools. The auxiliary train and val splits also have source tables. Supply prepared stereo crops and rendered RGB frames to evaluation until the historical FOA renderer has been pinned. [Sphere360 source metadata](https://huggingface.co/datasets/omniaudio/Sphere360) |
| AudioCaps | Stage 1 train/val and semantic retrieval | Ten-second audio source windows and approved caption/event metadata. [AudioCaps source](https://github.com/cdjkim/audiocaps) |
| MS COCO 2017 | Stage 1 train/val | Source image ID and approved spatial object annotations. Distance is masked. [COCO downloads](https://cocodataset.org/#download) |

Check source access and publication terms for the exact data version.
[YouTube Terms of Service](https://www.youtube.com/t/terms)

## Downloadable split files

The [annotated release](release/) contains train, val and test JSONL for both
datasets. [Source tables](release/sources/) list YouTube IDs, URLs, checked
source windows and media basenames. The [reproduction guide](SOURCES.md)
documents split provenance, coverage and commands for the accompanying
[download and preparation script](reproduce.py). From this directory, run
`bash reproduce_splits.sh smoke local` to check all six splits after setup.

## Manifest and preparation

Use UTF-8 JSONL with a unique `sample_id` per row and an explicit `train`,
`val`, or `test` split. Supply `source_id`, `caption`, and optional
`events`. Audio datasets require absolute source `start` and `end` in
seconds. Binaural extraction uses the released frame indices, or `frame_time` in a custom manifest. Sphere360 can
record a `view` object with `yaw`, `pitch`, `fov`, `projection`,
and `foa_format`. Each event has `event_id`, `text`, and a modality
of `audio_visual`, `audio_only`, or `visual_only`. Add optional
`cluster_id` and known `spatial` class IDs.

The following metadata row uses synthetic IDs.

```json
{"sample_id":"example-train-1","dataset":"binaural","split":"train","source_id":"example-source","caption":"A bell rings.","start":10,"end":12,"frame_time":11,"events":[{"event_id":"1","text":"bell","modality":"audio_visual","spatial":{"azimuth":5,"elevation":2}}]}
```

`sources.json` maps source IDs to local filenames. The preparation command
writes local crops and a separate media map keyed by sample ID.
The optional Binaural `--frame-indices` crosswalk selects the historical
frame by index in a two-second, 3 fps extraction. It takes precedence over
`frame_time` and avoids relying on approximate times. Pre-rendered Sphere360
pairs from `reproduce.py index sphere360` use event-level `view_id` keys,
each mapping to an `audio` and an `image` path.

```bash
scenebind validate-data local/manifest.jsonl --split test
scenebind prepare local/manifest.jsonl --dataset binaural --split test \
  --sources local/sources.json --output-dir prepared --media-map local/prepared.json \
  --frame-indices local/reconstruction/binaural_test_frame_indices.jsonl
```

For cleared Stage 1 metadata, the export command reads the known historical
input formats and omits stored absolute media paths.

```bash
scenebind export-data audiocaps train local/AudioCaps/text_embeddings/train_text_embs.pt local/audiocaps-train.jsonl
scenebind export-data coco val local/MSCOCO/data/val.json local/coco-val.jsonl
```

## Historical training inputs

The training launcher consumes the prepared SceneBind training layout.
`configs/training-inputs.example.json` lists the required roots.

- Binaural uses local audio and image files, training and validation
  annotation JSON, and the two training/validation exclusion lists named
  `<split>_cluster_spatial_modality_clip_ids.txt`.
- Binaural and COCO use `text_features/{train,val}_{text,scene}_features.pt`
  under their respective feature roots, plus
  `siglip2_trunk_features/feat_batch_*.pt` and
  `siglip2_trunk_features_flip/feat_batch_*.pt`.
- AudioCaps uses `text_embeddings/{train,val}_text_embs.pt` and the local
  AudioCaps waveforms referenced by those caches.
- COCO keeps the same feature folders under `preprocessed_features/`
  beside its `train.json` and `val.json`.

Keep the public JSONL and the local feature/loader artifacts separate.
The release reconstruction status is tracked in [open items](../docs/OPEN_ITEMS.md).
