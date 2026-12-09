---
license: bsd-3-clause
arxiv: 2607.15265
library_name: pytorch
pipeline_tag: feature-extraction
tags:
- scene-understanding
- audio-visual
- retrieval
- grounding
---

# SceneBind checkpoints

SceneBind encodes binaural audio, images and text with global semantic
embeddings and object slots. [Paper](https://arxiv.org/abs/2607.15265) ·
[Project](https://scenebind.github.io/) ·
[Code](https://github.com/shlizee/SceneBind) ·
[Dataset](https://huggingface.co/datasets/uwneuroai/SceneBind-data) ·
[Hugging Face Demo](https://huggingface.co/spaces/lasiafei/SceneBind-Demo)

| Directory | Slots | Use |
| --- | ---: | --- |
| `ground/` | 10 | Compact object and spatial grounding |
| `retrieval_ft/` | 10 | Compact retrieval and generated-content scoring |
| `ground_50slot/` | 50 | Full Ground checkpoint and the main Sphere360 preset |
| `retrieval_ft_50slot/` | 50 | Full Retrieval FT checkpoint and the main Binaural preset |

Each variant contains `latest.pt` and `config.json`. See `manifest.json`
for file checksums and required base-weight hash. The release files use
`scenebind-weights-v1` and retain the trained SceneBind layers and alignment
projection. Load them with the SceneBind API and a separate, authorized
M2D-CLAP source checkout and base weight file. The runtime verifies the exact
base file hash and strictly loads the combined state. The [M2D runtime and
license](https://github.com/nttcslab/m2d/tree/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3)
are maintained upstream. The [third-party setup](../third_party/README.md)
fetches the pinned OpenCLIP SigLIP2 image and text encoder and the authorized
M2D dependencies directly from their providers.

SceneBind handles two-second stereo audio, one image frame, and object text.
Directions and distances are predicted as bins. Evaluation assumes comparable
audio channel order, view conventions, and preprocessing. The selected
checkpoints support inference, with the paper training workflow documented
separately.

## How to use

Use Python 3.10 or newer in a virtual environment. Install matching PyTorch
and torchaudio builds for your platform, then install the SceneBind code from the matching release checkout. If the
checkout requires access, use your authorized checkout or release source archive
and start at the install command.

```bash
git clone https://github.com/shlizee/SceneBind.git
cd SceneBind
python -m pip install -e '.[models]' huggingface-hub
# Use --m2d only for use authorized under NTT's evaluation license.
python third_party/fetch.py --siglip2 --m2d --output-dir local
```

The script stores SigLIP2 in `local/siglip2` and the pinned source and base
checkpoint in `local/m2d/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/`.
Install FFmpeg and ffprobe for video preparation.

### Download checkpoints

Set `SCENEBIND_MODEL_REPO` to this Hub model repo ID and
`SCENEBIND_MODEL_REVISION` to a full commit SHA from its Files and versions
tab. For a private or gated repo, authenticate with `hf auth login` after
obtaining access. Run these commands from the SceneBind code checkout.

```bash
export SCENEBIND_MODEL_REPO=uwneuroai/SceneBind
export SCENEBIND_MODEL_REVISION=MODEL_COMMIT_SHA
export SCENEBIND_MODEL_DIR=local/checkpoints
hf download "$SCENEBIND_MODEL_REPO" --revision "$SCENEBIND_MODEL_REVISION" \
  --include 'ground/*' --include 'retrieval_ft/*' --include manifest.json --local-dir "$SCENEBIND_MODEL_DIR"
```

For a staged export on disk, set `SCENEBIND_MODEL_DIR` to the directory
already containing the variant folders and skip the download. For 50-slot
inference, download `ground_50slot/*` and `retrieval_ft_50slot/*` and pass
those directory names to `load_model`.

### Try the Church Bells example

Use Binaural test sample `binaural:test:000727` (296–298 seconds) and query
**Church bells ringing**. The [example guide](https://github.com/shlizee/SceneBind/blob/main/demo/README.md#quickstart-church-bells)
shows how to prepare the input files locally under the source terms and run
grounding, retrieval, or video scoring.

### Load the model and encode inputs

Run the Python snippets in order from the checkout root. Set
`example` to the prepared Church Bells directory or use matching local
stereo audio and RGB files.
Use audio and a frame from the same interval when scoring an audio-video pair.

```python
import os
from pathlib import Path

import torch
from scenebind import SceneBind, SpatialQuery

checkpoints = Path(os.environ["SCENEBIND_MODEL_DIR"])
m2d_root = Path("local/m2d/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3")
example = Path("local/church-bells/binaural/test/binaural_test_000727")
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(variant):
    return SceneBind.from_checkpoint(
        checkpoints / variant,
        m2d_source=m2d_root / "source",
        m2d_weights=(
            m2d_root / "m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025" / "checkpoint-30.pth"
        ),
        siglip_snapshot="local/siglip2",
        device=device,
    )

model = load_model("ground")
audio = model.encode_audio(example / "audio.wav", start_sec=0)
image = model.encode_image(example / "frame.jpg")
text = model.encode_text("A bell rings.", clauses=["a bell"])
print(audio.global_embedding.shape, len(audio.slots))
```

`model.localize_av(example / "audio.wav", example / "frame.jpg")` returns
the sounding-region mask and heatmap. The [reproduction guide](https://github.com/shlizee/SceneBind/blob/main/docs/REPRODUCE.md)
covers Binaural Table 1, the Sphere360 hard pool and Ego-AV-Loc.

Each encoder returns a `Scene` with a global embedding and available slots.
`encode_audio` takes a two-second stereo window. Use `encode_audiocaps`
for the ten-second semantic audio branch. See the [technical guide](https://github.com/shlizee/SceneBind/blob/main/docs/TECHNICAL.md)
for tensor input shapes, preprocessing and spatial bins.

### Locate a sound or identify what is in a direction

Use Ground for both grounding directions. `ground` returns one hit or an
empty list. `perceive` ranks slots using the requested coordinates and can
label them from a supplied vocabulary.

```python
for hit in model.ground(audio, "a bell"):
    print(hit.spatial, hit.confidence, hit.score)

left = SpatialQuery.from_coordinates(azimuth_deg=-45)
for hit in model.perceive(audio, left, vocabulary=["bell", "traffic"])[:3]:
    print(hit.label, hit.spatial, hit.score)
```

### Search images from a text query or a direction

Use Retrieval FT. Encode both sides with the same checkpoint. Include object
clauses in text queries to supply slots for reranking.

```python
del model
model = load_model("retrieval_ft")
query = model.encode_text("A bell rings in a square.", clauses=["a bell"])
images = {
    "bells": model.encode_image("media/church-bells.jpg"),
    "street": model.encode_image("media/street.jpg"),
}

for hit in model.retrieve(query, images, limit=2):
    print(hit.sample_id, hit.score, hit.global_score, hit.slot_score)

for hit in model.retrieve_spatial(left, images):
    print(hit.sample_id, hit.score)
```

Retrieval reranking lets each query slot independently choose its highest-scoring
candidate slot. Multiple query slots can select the same candidate.

### Label slots without a query

Use the Ground checkpoint with `model.label_slots` to label each supplied
scene. It returns one list per scene, sorted by descending slot confidence,
with slots at or below the threshold omitted. The demo supplies the selected
COCO categories, AudioCaps / AudioSet categories, or their union.

```python
audio_slots, image_slots = model.label_slots(
    (model.encode_audio("media/bells.wav"), model.encode_image("media/bells.jpg")),
    vocabulary=("bell", "person", "building"), threshold=0.05,
)
```

### Score generated audio and video

Use Retrieval FT and install FFmpeg and ffprobe to score a video directly.
`score_video` takes a two-second stereo audio window and samples video at 4 fps.
For each visual pair it returns the frame with the highest combined score.
The optional reference video is sampled at matching clip-relative times.

```python
scores = model.score_video(
    "media/generated.mp4", reference="media/reference.mp4",
    caption="A bell rings in a square.", start_sec=6,
)
for pair, result in scores.items():
    print(pair, result.score.combined_score, result.frame_time_sec)
```

To score already extracted media, use a stereo audio file and one frame.
The optional caption adds audio-text and image-text comparisons. A reference
mapping adds audio-audio or image-image scores for the supplied modalities.

```python
scores = model.score_generated(
    {"audio": "media/church-bells.wav", "image": images["bells"]},
    caption="A bell rings in a square.",
    reference={"image": "media/street.jpg"},
)
for pair, score in scores.items():
    print(pair, score.global_score, score.slot_score, score.spatial_score, score.combined_score)
```

## Training and evaluation

The Ground checkpoint comes from Stage 1 training on Binaural, AudioCaps and
COCO. Retrieval FT warm-starts Ground and fine-tunes on Binaural. The paper
reports retrieval and grounding on Binaural and held-out Sphere360. See the
[paper](https://arxiv.org/abs/2607.15265) for the evaluation protocols and results.

## Acknowledgments

- **M2D-CLAP.** Daisuke Niizumi and colleagues at NTT developed the frozen audio encoder used by SceneBind. SceneBind uses the upstream source and base weights without changes. [Paper](https://arxiv.org/abs/2503.22104) · [Upstream weight release](https://github.com/nttcslab/m2d/releases/tag/v0.5.0) · [NTT evaluation agreement](https://github.com/nttcslab/m2d/blob/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/LICENSE.pdf)
- **COCO 2017.** Tsung-Yi Lin and colleagues and the COCO Consortium provided image annotations used in Stage 1. The SceneBind export reformats the annotations and adds spatial bins. [Paper](https://doi.org/10.1007/978-3-319-10602-1_48) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **AudioCaps.** Chris Dongjoo Kim, Byeongchang Kim, Hyunmin Lee, and Gunhee Kim provided audio captions used in Stage 1. [Paper](https://aclanthology.org/N19-1011/) · [Dataset terms](https://github.com/cdjkim/audiocaps#citation) · [MIT software license](https://github.com/cdjkim/audiocaps/blob/9da84a14b7bc55cd2acc882286fae3812bc17ab6/LICENSE)

## License

SceneBind checkpoints and setup scripts are released under the
[BSD Modified License](https://huggingface.co/uwneuroai/SceneBind/blob/main/LICENSE).
The SceneBind exports exclude the frozen M2D tensors. The upstream M2D-CLAP
source and base checkpoint are obtained directly from NTT and used under the
[NTT evaluation license](https://github.com/nttcslab/m2d/blob/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/LICENSE.pdf).
The evaluation grant covers internal noncommercial evaluation. Obtain separate
authorization from NTT for hosted use outside that grant.

## Citation

```bibtex
@inproceedings{chen2026scenebind,
  title={SceneBind: Binding What and Where Across Vision, Audio, and Language},
  author={Mingfei Chen and Zijun Cui and Ruoke Zhang and Hyeonggon Ryu and Eli Shlizerman},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=LfcBS0p58e}
}
```
