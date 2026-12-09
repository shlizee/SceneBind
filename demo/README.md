# SceneBind demo

Select a thumbnail in a task's example library to load its inputs, preview its
media, and jump to the preset's scoring window. Use headphones for binaural
examples. The media credits appear with the loaded examples. Retrieval shows
each ranked image, caption or playable audio clip beside its scores. Audio
previews preserve the source channels. Gen Score has
separate video players and stereo audio previews for the generated and reference
clips.

| Tab | Input | Result |
| --- | --- | --- |
| Grounding | Stereo audio or an image, with a text query or spatial coordinates | Slot labels, direction and distance bins, confidence, and match score |
| Retrieval | One of six directed audio, image and text pairs, with up to eight candidates | Candidate ranking and global and slot scores |
| Gen Score | Generated video, optional reference video and caption | Available AV, AT, VT, AA, and VV scores, with the best sampled frame time for visual pairs |
| AV Localization | Stereo audio and its matching frame | Sounding-region mask and an overlay |

Grounding and AV Localization use the **Ground** checkpoint. Retrieval and Gen Score use
**Retrieval FT**. Each can be a compatible 10-slot or 50-slot, two-second
checkpoint. Use two different checkpoint folders, each with `config.json`
and `latest.pt`. Gen Score reports audio pairs when the relevant upload
has two audio channels.

## Grounding vocabularies

With **Default**, select AudioCaps / AudioSet, COCO, or both, and choose
audio, image, or both. **Show slots** labels every slot with confidence
above 0.05 and sorts by descending confidence within each modality.
Label similarity is the cosine similarity to the selected label.

With **Custom**, use **Text → location** to enter a phrase or
**Location → text** to enter candidate labels and select at least one
spatial axis. Choose from seven forward azimuth, five elevation,
and four distance bins.

The [AudioCaps](https://audiocaps.github.io/) preset uses the 527 sound
classes from the [AudioSet class index](https://research.google.com/audioset/download.html).
The COCO preset uses the 80 thing categories from the
[COCO Panoptic category file](https://github.com/cocodataset/panopticapi/blob/7bb4655548f98f3fedc07bf37e9040a992b054b0/panoptic_coco_categories.json).
The included [category lists](vocabularies.json) record their sources and licenses.

## Run locally

Install the package and demo dependencies from the repository root. FFmpeg
and ffprobe must be available on PATH. Follow the [quickstart](../README.md#quickstart)
for M2D and SigLIP2. Place the two variant folders from an available export
under `local/checkpoints/` or set the variables to your own directories.

```bash
python -m pip install -e '.[models]' -r demo/requirements.txt
export SCENEBIND_GROUND_CHECKPOINT=local/checkpoints/ground
export SCENEBIND_RETRIEVAL_CHECKPOINT=local/checkpoints/retrieval_ft
M2D_ROOT=local/m2d/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3
export SCENEBIND_M2D_SOURCE="$M2D_ROOT/source"
export SCENEBIND_M2D_WEIGHTS="$M2D_ROOT/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth"
export SCENEBIND_SIGLIP_SNAPSHOT=local/siglip2
python -m demo.app
```

Open the localhost URL printed by Gradio. The model paths are configured
server-side. Browser and client requests supply media and queries.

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

# Label the confident slots in the audio and image.
slots, message = client.predict(
    handle_file("media/bells.wav"), handle_file("media/bells.jpg"),
    "Audio and image", ["AudioCaps / AudioSet", "COCO"], 0, api_name="/ground_slots",
)

# Find the location of a sound.
grounding, message = client.predict(
    handle_file("media/bells.wav"), "Text → location", "a bell",
    None, None, None, "", 0, api_name="/ground",
)

# Rank candidate images from a text query.
ranking = client.predict(
    "Text → Image", "a bell ringing", None,
    [handle_file("media/bells.jpg"), handle_file("media/street.jpg")], "",
    api_name="/retrieve_cross_modal",
)

# Compare the two-second windows starting at 6s.
scores, message = client.predict(
    handle_file("media/generated.mp4"), handle_file("media/reference.mp4"),
    "A bell rings.", 6, api_name="/gen_score_video",
)
```

Use `client.view_api()` for the endpoint schemas. Grounding and video scoring
return a table and a status message. The Grounding UI also exposes
`/ground_categories` for spatial class IDs and built-in vocabularies.
Retrieval returns a table. For text
candidates, pass one caption per line in the final argument and `None` for the
candidate files. A text query can include object lines after its caption in
the form `object | azimuth | elevation | distance`, using degrees and meters.
Both video scoring endpoints sample at 4 frames per second and retain the
highest combined score for each visual pair. `/gen_score_video` includes the
winning frame time and separate rows for the reference clip's internal scores.
`/gen_score` uses the original columns and pair labels.

## Prepare a Hugging Face Space

Create a Gradio Space. The packaging command creates a clean upload directory
with the Space card, app configuration, Python and system dependencies,
SceneBind code, and license notices.

```bash
python -m demo.package_space ../scenebind-space
hf upload OWNER/SPACE ../scenebind-space --type space
```

Start with a private Space and compatible GPU hardware for a hosted smoke
test. Select the hardware in the Space settings. The app loads checkpoints
lazily and keeps one checkpoint resident at a time.

| Space setting | Value |
| --- | --- |
| `SCENEBIND_MODEL_REPO` | Approved checkpoint repo ID, such as `OWNER/scenebind-checkpoints` |
| `SCENEBIND_MODEL_REVISION` | Full commit SHA containing both checkpoint folders |
| `SCENEBIND_GROUND_SUBDIR`, `SCENEBIND_RETRIEVAL_SUBDIR` | Set only when the folders differ from `ground` and `retrieval_ft` |
| `SCENEBIND_M2D_SOURCE`, `SCENEBIND_M2D_WEIGHTS` | Paths to an authorized M2D checkout and weight file available inside the Space runtime |
| `SCENEBIND_SIGLIP_SNAPSHOT` | Optional local SigLIP2 snapshot, otherwise the app fetches the pinned public revision |
| `SCENEBIND_EXAMPLES_DIR` | Optional directory containing the example catalog and media available to the Space runtime |
| `SCENEBIND_DEVICE` | `auto` by default, or `cuda` to require GPU |
| `HF_TOKEN` | Space secret if the model repo is private or gated. Grant read access to the required repo. |

The local checkpoint path settings can also point to mounted files in a
hosted environment. Set path values to locations visible to the Space
runtime. Validate the approved hosting route for M2D before uploading or
exposing the Space. The staged Hub export uses a separate M2D base. Historical full checkpoints
embed M2D weights.
See [dependency provenance](../docs/DEPENDENCIES.md) for the upstream terms.

[Spaces configuration](https://huggingface.co/docs/hub/spaces-config-reference) ·
[Space secrets and hardware](https://huggingface.co/docs/hub/spaces-overview)

## Quickstart: Church Bells

The Church Bells example uses Binaural test window `binaural:test:000727`
at 296–298 seconds. Use **Church bells ringing** as the text query and
**Bells ring above a busy public square** as the video caption.
[Sample viewer](https://scenebind.github.io/#sample-viewer) ·
[Original source](https://www.youtube.com/watch?v=8VoZDct2OwI) ·
[Private ZeroGPU demo](https://huggingface.co/spaces/lasiafei/SceneBind-Demo)

From the GitHub checkout, install FFmpeg with ffprobe and the Python
dependencies below. If you have permission to obtain the original streams,
prepare the exact released window and representative frame locally:

```bash
python -m pip install -e '.[models]' 'yt-dlp==2026.11.23'
python -m scripts.prepare_demo_example --output local/church-bells
```

The resulting `local/church-bells/binaural/test/binaural_test_000727`
directory contains `audio.wav`, `frame.jpg`, and `clip.mp4`. The script also
writes the released label to `local/church-bells/annotation.json`. Use
`--metadata-only` to fetch just that label. Full preparation creates
an example catalog for `SCENEBIND_EXAMPLES_DIR=local/church-bells`. Use
`--source-video` and optionally `--source-audio` to prepare already obtained
full-length originals. Upload the stereo WAV to
Grounding and enter the query. In Retrieval, use the WAV as the query and
add the frame alongside another image. To try Gen Score, supply `clip.mp4`
and enter the caption. The source files and
prepared media stay local until you choose to submit them to a demo you can access.

## Binaural test examples

Set `SCENEBIND_EXAMPLES_DIR` to a directory containing `examples.json` and the
associated media. For each row, set a unique `name`, a stereo WAV `audio` and a JPEG
`image` relative to that directory. Use `tasks` to list the example libraries
that should show the row. Valid tasks are `ground`, `retrieve`, `gen_score`, and
`localize_av`. Omit `tasks` to include a legacy example in all four libraries.

- Grounding requires `query`. Retrieval requires `caption` so the example can be
  used in directions involving text.
- Retrieval can set `candidates` to a list of example names for a curated pool.
  Candidate-only rows use `"tasks": []` and supply a caption, WAV and JPEG.
  An optional `retrieval_query` supplies the preset's text query and spatial lines.
- Gen Score requires a `video` MP4 and a `caption`. Use `reference` for the paired
  MP4 and `reference_audio` for its two-second WAV preview.
- `start` is the scoring offset in seconds, relative to the input clip. For a
  nonzero offset in Grounding or AV Localization, provide the two-second WAV
  playback excerpt as `preview_audio`. In Gen Score, supply the WAV excerpt as
  `audio`. Retrieval uses the first two seconds of the input WAV.
- Set `source` and `source_url` for media credits, along with `reference_source`
  and `reference_url` for a comparison reference.

The Space includes [Ego-AV-Loc excerpts](assets/ego-av-loc/README.md) for AV
Localization. Upload your own inputs or set a local catalog to use recordings
obtained under their source terms.
