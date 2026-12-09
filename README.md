<h1 align="center">SceneBind: Binding What and Where Across Vision, Audio, and Language</h1>

<p align="center">
  <a href="https://neurips.cc/virtual/2026/loc/atlanta/poster/153396"><img src="https://img.shields.io/badge/NeurIPS%202026-Spotlight-7D3CFF?style=flat-square" alt="NeurIPS 2026 Spotlight"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.15265"><img src="https://img.shields.io/badge/Paper-arXiv%3A2607.15265-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
  <a href="https://scenebind.github.io/"><img src="https://img.shields.io/badge/Project%20Page-3A6EA5?style=flat-square&amp;logo=googlechrome&amp;logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/datasets/uwneuroai/SceneBind-data"><img src="https://img.shields.io/badge/Dataset-FFD21E?style=flat-square&amp;logo=huggingface" alt="Hugging Face dataset"></a>
  <a href="https://huggingface.co/uwneuroai/SceneBind"><img src="https://img.shields.io/badge/Model%20Weights-FFD21E?style=flat-square&amp;logo=huggingface" alt="Hugging Face model weights"></a>
  <a href="https://huggingface.co/spaces/lasiafei/SceneBind-Demo"><img src="https://img.shields.io/badge/Hugging%20Face-Demo-FFD21E?style=flat-square&amp;logo=huggingface" alt="Hugging Face Demo"></a>
</p>

<h4 align="center">
  <a href="https://www.mingfeichen.com/">Mingfei Chen</a><sup>1</sup>,
  <a href="https://zijuncui.com/">Zijun Cui</a><sup>1,2</sup>,
  <a href="https://ruokezhang.github.io/en/">Ruoke Zhang</a><sup>1</sup>,
  <a href="https://sites.google.com/view/hyeonggonryu">Hyeonggon Ryu</a><sup>3</sup>,
  <a href="https://faculty.washington.edu/shlizee/NW/team.html">Eli Shlizerman</a><sup>1</sup>
  <br>
  <sup>1</sup>University of Washington ·
  <sup>2</sup>University of Texas at Dallas ·
  <sup>3</sup>Hankuk University of Foreign Studies
</h4>

## Overview

This is the official repository for **SceneBind: Binding What and Where Across Vision, Audio, and Language**.
SceneBind represents realistic scenes as semantic-spatial entities, jointly
modeling what is present and where it is across vision, binaural audio, and
language.

[Technical guide](docs/TECHNICAL.md) · [Data guide](data/README.md) ·
[Dependency provenance](docs/DEPENDENCIES.md) · [Gradio demo](demo/README.md) · [Hugging Face release](docs/HF_RELEASE.md)

## Release artifacts

| Artifact | Contents |
| --- | --- |
| [GitHub code](https://github.com/shlizee/SceneBind) | Python API, inference and evaluation code |
| [Hugging Face model](https://huggingface.co/uwneuroai/SceneBind) | Four SceneBind checkpoints, configs and manifests. [Snapshot](https://huggingface.co/uwneuroai/SceneBind/tree/01f6645ebff25d10d16123e4992ed4e4fb637b14) |
| [Hugging Face dataset](https://huggingface.co/datasets/uwneuroai/SceneBind-data) | Annotations, source tables and frozen evaluation pools. [Snapshot](https://huggingface.co/datasets/uwneuroai/SceneBind-data/tree/e039eb8b08a1129e0fdeb0598444f5a7ae2f6b52) |
| [Hugging Face Demo](https://huggingface.co/spaces/lasiafei/SceneBind-Demo) | Gradio grounding, retrieval and video scoring |

If a Hub artifact requires authentication, run `hf auth login` with an
account that has access.

## Quickstart

Use Python 3.10 or newer, compatible PyTorch and torchaudio builds, and
FFmpeg for video preparation. From this checkout:

```bash
python -m pip install -e '.[models]' huggingface-hub
# Use --m2d only for use authorized under NTT's evaluation license.
python third_party/fetch.py --siglip2 --m2d --output-dir local
export SCENEBIND_MODEL_DIR=local/checkpoints
hf download uwneuroai/SceneBind --revision 01f6645ebff25d10d16123e4992ed4e4fb637b14 \
  --include 'ground/*' --include 'retrieval_ft/*' \
  --local-dir "$SCENEBIND_MODEL_DIR"
```

The [third-party setup](third_party/README.md) pins the upstream models and
describes their terms. Use the [Church Bells quickstart](demo/README.md#quickstart-church-bells)
to prepare Binaural test sample `binaural:test:000727`, or supply matching
stereo audio and image files of your own. In the Space, use the query
**Church bells ringing** on the Grounding tab with the prepared clip.

### Load the model and encode inputs

Run the Python snippets in order from the checkout root. The example uses
the stereo audio and frame prepared by the Church Bells quickstart and a
second RGB candidate at `local/street.jpg`.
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

Each encoder returns a `Scene` with a global embedding and available slots.
`encode_audio` takes a two-second stereo window. Use `encode_audiocaps`
for the ten-second semantic audio branch. See the [technical guide](docs/TECHNICAL.md)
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
    "bells": model.encode_image(example / "frame.jpg"),
    "street": model.encode_image("local/street.jpg"),
}

for hit in model.retrieve(query, images, limit=2):
    print(hit.sample_id, hit.score, hit.global_score, hit.slot_score)

for hit in model.retrieve_spatial(left, images):
    print(hit.sample_id, hit.score)
```

Retrieval reranking lets each query slot independently choose its highest-scoring
candidate slot. Multiple query slots can select the same candidate.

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

The [Gradio demo](demo/README.md) accepts video files directly and includes
examples of its Python client API.

### Localize a sounding region

Use the Ground checkpoint with the audio and image from the same scene.
`localize_av` returns a heatmap and boolean segmentation mask at the input
image resolution.

```python
from PIL import Image

ground_model = load_model("ground")
region = ground_model.localize_av(example / "audio.wav", example / "frame.jpg")
Image.fromarray((region.mask.numpy() * 255).astype("uint8")).save("local/sounding-region.png")
```

The hosted demo exposes the same workflow in **AV Localization**.

## Reproduce the paper evaluations

Use [the reproduction guide](docs/REPRODUCE.md) to run the SceneBind rows for
Table 1 and the Sphere360 hard pool with a single command. The guide also
covers Ego-AV-Loc, which evaluates sounding-region masks from Table 7.

## CLI, training and tests

```bash
python -m scenebind --help
python -m scenebind train configs/training-inputs.example.json --dry-run
python -m pip install -e '.[test]'
python -m pytest tests
```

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

## Acknowledgments

- **M2D-CLAP.** Daisuke Niizumi and colleagues at NTT developed the frozen audio encoder used by SceneBind. SceneBind uses the upstream source and base weights without changes. [Paper](https://arxiv.org/abs/2503.22104) · [Upstream weight release](https://github.com/nttcslab/m2d/releases/tag/v0.5.0) · [NTT evaluation agreement](https://github.com/nttcslab/m2d/blob/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/LICENSE.pdf)
- **COCO 2017.** Tsung-Yi Lin and colleagues and the COCO Consortium provided image annotations used in Stage 1. The SceneBind export reformats the annotations and adds spatial bins. [Paper](https://doi.org/10.1007/978-3-319-10602-1_48) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **AudioCaps.** Chris Dongjoo Kim, Byeongchang Kim, Hyunmin Lee, and Gunhee Kim provided audio captions used in Stage 1. [Paper](https://aclanthology.org/N19-1011/) · [Dataset terms](https://github.com/cdjkim/audiocaps#citation) · [MIT software license](https://github.com/cdjkim/audiocaps/blob/9da84a14b7bc55cd2acc882286fae3812bc17ab6/LICENSE)

We also credit the SigLIP2 team for the frozen image and text encoder, the
SELDNet and SpatialCLAP teams for the spatial audio design and baselines,
and the Binaural, Sphere360, and Ego-AV-Loc teams and reviewers.

## License

Original SceneBind release code and the Hugging Face checkpoints use the
[BSD Modified License](LICENSE). The authors' earlier SceneBind engine retains
its [BSD-2-Clause license](scenebind/_engine/LICENSE).
See the [dependency provenance](docs/DEPENDENCIES.md) for external code and
model terms and the [demo media credits](demo/assets/ego-av-loc/README.md) for
the terms of the bundled examples.
