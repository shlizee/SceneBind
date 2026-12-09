# SceneBind technical guide

## Checkpoints and inputs

Use a 10-slot or 50-slot M2D-based Ground or Retrieval FT checkpoint.
`SceneBind.from_checkpoint` accepts a directory with `latest.pt` and
`config.json`, or a checkpoint file with an adjacent config. The backend uses
strict model loading. The Hub export uses `scenebind-weights-v1` and
strictly restores frozen M2D from the matching separate base file.
Keep checkpoints outside the repository and use only
trusted artifacts. The `trusted_checkpoint` option is for a trusted legacy
checkpoint that cannot load with PyTorch's restricted loader.

The tested SigLIP2 snapshot exposes `open_clip_model.safetensors`,
`tokenizer.json`, and tokenizer configuration. For example, obtain it with
the Hugging Face CLI using its recorded upstream revision.

```bash
hf download timm/ViT-SO400M-16-SigLIP2-256 \
  --revision 8b4c2efdfd48e0d72644df99ed5dc20c110fc352 \
  --include 'open_clip_model.safetensors' --include 'tokenizer*' \
  --include 'special_tokens_map.json' --local-dir local/siglip2
```

| Input | Entry point | Processing |
| --- | --- | --- |
| Binaural audio | `encode_audio` | Crop two seconds, preserve stereo, resample to 32 kHz, and right-pad to the historical 10-second tensor shape. The model resamples to 16 kHz internally. |
| AudioCaps | `encode_audiocaps` | Crop up to ten seconds at 16 kHz and use the semantic-only branch. Prepared inputs are 10-second mono files. |
| Image | `encode_image` | Encode one RGB frame with frozen SigLIP2 and pass the 256 × 1152 visual tokens to the scene decoders. |
| Text | `encode_text` | Encode the caption and optional object clauses with frozen SigLIP2. Supply known spatial classes explicitly with `(text, SpatialQuery(...))`. |

Audio tensor inputs have shape `[channels, samples]`. Pass `sample_rate`
for tensors with a rate other than 32 kHz for Binaural or 16 kHz for
AudioCaps. File inputs use their stored sample rate and accept `start_sec`.
Operations accept typed `Scene` values, so downstream applications can retain
encoded representations and implement their own storage.

## Spatial operations

`ground(scene, text)` selects a slot with semantic cosine times confidence.
Slots are gated at confidence 0.05, with a highest-confidence fallback. It
returns a one-element list or an empty list when the best match fails confidence
or semantic similarity (0.5). Slot directions are discrete classes. Use
`SpatialQuery.from_coordinates` to quantize azimuth and elevation in degrees
and distance in meters.

`perceive(scene, query, vocabulary=...)` ranks slots based on the requested
spatial distributions and confidence. It returns slot semantic embeddings.
With a vocabulary, it also returns the nearest text label. Audio, image, and
text clauses with explicit locations can supply slots. AudioCaps semantics and
unlocated text have no spatial evidence.

| Axis | Classes |
| --- | --- |
| Azimuth | Class 0 covers behind (angles below −170° or at/above +170°). Classes 1–13 use consecutive edges `[-170, -150, -120, -90, -60, -30, -10, 10, 30, 60, 90, 120, 150, 170]`. Negative is left, positive is right. |
| Elevation | Classes 0–4 follow `[-90, -30, -10, 10, 30, 90]`, from below to above. |
| Distance | Classes 0–3 use edges `[0, 1.5, 5, 10, +∞)` in meters. |

## Retrieval and generation scoring

`retrieve(query, candidates)` ranks global cosine and reranks the leading
50 candidates with confidence-weighted best-slot matching. The slot agreement
uses probability dot products with azimuth/elevation/distance weights 2:1:1.
Scores are normalized inside the reranking block with a slot weight of 0.05
for AV and 0.5 for a text leg. The result keeps the remaining candidates in
global order. Use `retrieve_spatial` with queried bins for spatial retrieval.

`score_generated` scores available two-second audio, representative image,
caption, and reference pairs. Scores report global, slot, spatial, and
combined values. Available pair keys are `a_v`, `a_t`, `v_t`, `a_a`,
and `v_v`. The generation policy chooses slots by raw semantic × spatial
score, uses equal-axis probability cosine, then aggregates slot scores by
geometric confidence. The reported spatial score is the mean of the selected
matches' agreement scores. Unavailable pairs are omitted.

## Training and evaluation

The training entry uses the first-party historical engine, the saved two-stage
architecture, a frozen M2D backbone and alignment projection, and cached,
frozen SigLIP2 visual and text features. See the [data guide](../data/README.md)
for the required local cache layout.

```bash
scenebind train configs/training-inputs.example.json --dry-run
scenebind train local/training-inputs.json --devices 8 --slots 50
scenebind train local/training-inputs.json --stage 2 --stage1-checkpoint local/ground/latest.pt
```

Stage 1 trains Binaural, AudioCaps, and COCO for 30 epochs at global batch 1024
and LR 1e-4. The dataset weights are 2, 0.5, and 0.5, with square-root size
sampling. Stage 2 warm-starts model weights with a fresh optimizer and trains
on Binaural for 30 epochs at global batch 512 and LR 5e-5. Sphere360 is
held out for the paper's zero-shot evaluation. The launcher returns
`stage1/latest.pt` and `stage2/latest.pt` only after successful runs.

Use `scenebind test` with `--split val` or `--split test`, a metadata
manifest and a prepared media map. Select a retrieval direction with
`--query-modality` and `--target-modality`. For scene retrieval or spatial
retrieval, supply a JSON array of ordered pools containing `query_id`,
`candidate_ids`, and `positive_ids`. Spatial pools also carry a `spatial`
object with class IDs. Grounding reads object annotations directly from the
manifest. The CLI reports R@1 and mAP or grounding recall and per-attribute
accuracy. It runs one task and modality direction per invocation.

```bash
M2D_ROOT=local/m2d/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3
scenebind test local/test.jsonl --dataset binaural --task grounding \
  --target-modality audio --media-map local/prepared.json \
  --checkpoint local/checkpoints/ground_50slot --m2d-source "$M2D_ROOT/source" \
  --m2d-weights "$M2D_ROOT/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth" \
  --siglip-snapshot local/siglip2 --device cuda
```

Use the [reproduction guide](REPRODUCE.md) for the frozen Binaural and
Sphere360 protocols and the Ego-AV-Loc localization workflow.

The [open items](OPEN_ITEMS.md) record what still needs work before claiming
numerical paper reproduction on complete public datasets.
