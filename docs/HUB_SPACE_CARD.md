---
title: SceneBind
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.15.2
python_version: "3.10"
suggested_hardware: zero-a10g
app_file: app.py
license: bsd-3-clause
---

# SceneBind

Locate objects and sounds, rank media across modalities, score generated
video, and segment a sounding region from stereo audio and a matching
frame. Grounding and AV Localization use the Ground checkpoint. Default
Grounding labels every slot above 0.05 confidence in audio, an image, or both.
Choose AudioCaps / AudioSet, COCO, or both, then select **Show slots**.
Slots are ranked by confidence within each modality. Custom Grounding supports
text-to-location and location-to-text with forward azimuth, elevation, and
distance categories. [Vocabulary sources and licenses](demo/vocabularies.json)
Retrieval and Gen Score use Retrieval FT. Choose among all six directed
audio, image and text retrieval pairs. Ranked results show each image,
caption or playable audio clip. Use headphones to hear the spatial cues in
the binaural examples. Gen Score compares stereo audio in a
two-second window and samples video at 4 fps. Each visual pair reports the
highest-scoring frame and its timestamp.

[Paper](https://arxiv.org/abs/2607.15265) · [Project](https://scenebind.github.io/) ·
[SceneBind Python model API](https://github.com/shlizee/SceneBind#quickstart) ·
[Model](https://huggingface.co/uwneuroai/SceneBind) ·
[Dataset](https://huggingface.co/datasets/uwneuroai/SceneBind-data)

AV Localization includes the exact stovetop frame from Figure 5 and two
companion Ego-AV-Loc excerpts from EPIC-KITCHENS-100. In **AV Localization**, select a thumbnail to load an Ego-AV-Loc excerpt.
The gallery includes the exact stovetop frame from Figure 5 and two companion
examples from EPIC-KITCHENS-100. Upload your own media for Grounding, Retrieval
and Gen Score. [Ego-AV-Loc media credits](demo/assets/ego-av-loc/README.md)

For the recorded **Church Bells** test window, use **Church bells ringing**. The
[quickstart](https://github.com/shlizee/SceneBind/blob/main/demo/README.md#quickstart-church-bells)
shows how to prepare the audio and frame locally from Binaural test sample
`binaural:test:000727`.

## Configure the Space

Set the following variables on your Space. The checkpoint download uses the
Ground and Retrieval FT folders from a single pinned model revision.

| Variable | Value |
| --- | --- |
| `SCENEBIND_MODEL_REPO` | `uwneuroai/SceneBind` |
| `SCENEBIND_MODEL_REVISION` | Full Hub commit SHA containing the checkpoint files |
| `SCENEBIND_GROUND_SUBDIR` | Defaults to `ground`. Set to `ground_50slot` for the 50-slot Ground model. |
| `SCENEBIND_RETRIEVAL_SUBDIR` | Defaults to `retrieval_ft`. Set to `retrieval_ft_50slot` for the 50-slot Retrieval FT model. |
| `SCENEBIND_M2D_SOURCE` | Runtime path to an authorized M2D checkout at commit `3d0c4de9447c404a8d3f9f37e04f53bc902e09b3` |
| `SCENEBIND_M2D_WEIGHTS` | Runtime path to the corresponding 2025 M2D-CLAP `checkpoint-30.pth` in its original directory name |
| `SCENEBIND_FETCH_M2D` | Set to `1` to obtain the pinned M2D checkout and verified weights directly from NTT when authorized by the upstream terms |
| `SCENEBIND_SIGLIP_SNAPSHOT` | Optional runtime path to a SigLIP2 snapshot. The app downloads the pinned snapshot by default. |
| `SCENEBIND_EXAMPLES_DIR` | Optional runtime directory with an `examples.json` catalog and media cleared for hosting. See the [example catalog format](https://github.com/shlizee/SceneBind/blob/main/demo/README.md#binaural-test-examples). |
| `SCENEBIND_DEVICE` | Defaults to `auto`, which uses CUDA when available. |
| `HF_TOKEN` | Space secret with read access if the model repository requires authentication |

The M2D checkout and base file must be available in the runtime under the
[upstream terms](https://github.com/nttcslab/m2d#pre-trainedfine-tuned-weights).
On ZeroGPU, the app prepares both checkpoints and shares one SigLIP2 encoder
at startup. On other hardware it loads checkpoints on demand.

## Run from this Space checkout

Install FFmpeg, ffprobe and libsndfile for your platform. Run with Python
3.10 or later. The following paths are relative to this directory. Use your
own checkpoint and base assets at these paths or change the variables.

```bash
python -m pip install -r requirements.txt
export SCENEBIND_GROUND_CHECKPOINT=local/checkpoints/ground
export SCENEBIND_RETRIEVAL_CHECKPOINT=local/checkpoints/retrieval_ft
export SCENEBIND_M2D_SOURCE=local/m2d
export SCENEBIND_M2D_WEIGHTS=local/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth
python -m demo.app
```

Both checkpoint folders need `config.json` and `latest.pt`. The local
checkpoint variables take precedence over the Hub model settings.

## Call the demo from Python

Run `python -m pip install gradio-client`. Set `SCENEBIND_DEMO_URL` to the
URL printed by your local app or set it to the repo ID of a deployed Space.
For a private Space, authenticate with a read token via `HF_TOKEN`. The
examples use your own files in `media/`, including one stereo WAV and one
MP4 with a stereo track for audio scores.

```python
import os

from gradio_client import Client, handle_file

client = Client(os.environ.get("SCENEBIND_DEMO_URL", "http://127.0.0.1:7860"))

# Label slots in stereo audio and its matching frame.
slots, message = client.predict(
    handle_file("media/bells.wav"), handle_file("media/bells.jpg"),
    "Audio and image", ["AudioCaps / AudioSet", "COCO"], 0, api_name="/ground_slots",
)

# Find the location of a sound.
grounding, message = client.predict(
    handle_file("media/bells.wav"), "Text → location", "a bell",
    None, None, None, "", 0, api_name="/ground",
)

# Rank two image candidates from a text query.
ranking = client.predict(
    "a bell ringing", None,
    [handle_file("media/bells.jpg"), handle_file("media/street.jpg")],
    api_name="/retrieve",
)

# Score a video's first two seconds against its caption.
scores, message = client.predict(
    handle_file("media/bells.mp4"), None, "A bell rings.", 0,
    api_name="/gen_score_video",
)

# Segment a sounding region in a matching frame.
overlay, mask = client.predict(
    handle_file("media/bells.wav"), handle_file("media/bells.jpg"),
    0, api_name="/localize_av",
)
```

Use `client.view_api()` for the endpoint schemas. Grounding and video scoring
return a table and a status message. Retrieval returns a table.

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
- **Demo vocabulary.** The COCO categories come from the COCO Consortium. The AudioCaps / AudioSet vocabulary uses names from Google AudioSet. AudioCaps provides captions on AudioSet. [Vocabulary credits and licenses](demo/vocabularies.json) · [AudioCaps paper](https://aclanthology.org/N19-1011/)

## License

Original SceneBind code uses the [BSD Modified License](LICENSE). The
historical SpaSet engine retains its [BSD-2-Clause license](scenebind/_engine/LICENSE).
The bundled [Ego-AV-Loc excerpts](demo/assets/ego-av-loc/README.md) are licensed
under CC BY-NC 4.0. Hosted use of the separately supplied M2D runtime requires
authorization under the [NTT terms](https://github.com/nttcslab/m2d/blob/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/LICENSE.pdf).
