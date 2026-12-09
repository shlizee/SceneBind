# SceneBind source tables and annotations

Each JSONL row is an annotated two-second source window. It includes a stable
`sample_id`, YouTube `source_id`, absolute `start` and `end` in seconds,
caption, and object/event annotations. Each download CSV joins to the JSONL by
`sample_id`. Sphere360 has one CSV row per rendered view. Join its `view_id` to
the corresponding event to recover the image/audio basename and labels.

| Dataset | Split | Annotated windows | Source videos | Media pairs | Annotation source |
| --- | --- | ---: | ---: | ---: | --- |
| Binaural | train | 38,430 | 5,496 | 38,430 | Historical loader and training annotation digest |
| Binaural | val | 1,048 | 338 | 1,048 | Local annotation mirror, verified cohort |
| Binaural | test | 1,066 | 432 | 1,066 | Frozen paper benchmark |
| Sphere360 | train | 6,316 | 2,902 | 142,572 | Auxiliary curation split |
| Sphere360 | val | 409 | 182 | 8,943 | Auxiliary curation split |
| Sphere360 | test | 97 | 86 | 4,277 | Frozen zero-shot paper benchmark |

In the code checkout, the files are under `data/release/`. In the Hugging Face
dataset they are at the root. For example, `binaural/val.jsonl` contains the
annotations and `sources/binaural_val.csv` contains the download table.
`source_manifest.json` records file sizes, record counts and SHA-256 digests.
CSV record counts exclude the header. In Hugging Face Datasets, use
`binaural` for train, validation and test, `sphere360_auxiliary` for train
and validation, and `sphere360` for the frozen test. The processing CLI
uses `val` for both validation files.

## What the filenames establish

The first 11 characters of a visual basename give the YouTube ID, including any
underscores or hyphens. The next underscore-delimited integer gives the
absolute start in seconds. For example, `-1A7u38nFnI_66.jpg` yields
`-1A7u38nFnI` and the interval [66, 68). The build checks the two-second end
against `audio_end`, checks both bounds against the parent start plus the
stored offsets, and checks the paired WAV basename. Fourteen retained Binaural
train windows extend past the nominal parent interval. Use the full source
and the CSV's absolute start and end for these rows.

For Binaural, `frame_index` selects the zero-based candidate from the historical
3 fps FFmpeg extraction. The filename timestamp identifies the beginning of
the audio window. Frame indices and approximate selected-frame times are
available in `reconstruction/`. Binaural validation uses the local mirror
with input SHA-256 `b13d09d6d2542debc43a84b2bfdd020ffbb185c85c93177c926fbe2b77fa6e7e`.
Its cohort matches the historical clip-ID checksum, including repeated legacy
IDs. The archived paper validation label file has a different checksum.
Spatial annotation wording and categorical labels can differ between versions.

For Sphere360, `-3OY-UFP2O4_80_obj0_slot_az0_el0.jpg` points to [80, 82) of
the original video. Its upstream ten-second parent is `-3OY-UFP2O4_75`.
All released Sphere360 parent keys occur in the upstream training list.
SceneBind defines its own splits. Auxiliary event IDs identify individual
views and `legacy_event_id` preserves the archive's repeated object-event key.
Two auxiliary train windows (42 views) had 12-character source identifiers and
were omitted. The frozen test retains 103 base views and 4,174 augmented views.
Its slot indices and the `reconstruction/` object target angles describe the
object within the view. Exact camera poses and renderer parity remain open.
[Upstream Sphere360 split at the checked revision](https://huggingface.co/datasets/omniaudio/Sphere360/blob/2814ee31f04c6f53b3a48f2764e1e7587c5a10cf/dataset/split/train.txt)

## Set up the scripts

Use Python 3.10 or later and an FFmpeg installation that includes ffprobe. From
the SceneBind code checkout, install the package and the two additional tools
for frame encoding and authorized YouTube downloads. Use the same Python
environment when running the commands below.

```bash
python -m pip install . Pillow "yt-dlp==2026.11.23"
python -m venv local/sphere360-tools
local/sphere360-tools/bin/python -m pip install "yt-dlp==2026.3.17"
export SPHERE360_YT_DLP="$PWD/local/sphere360-tools/bin/yt-dlp"
ffmpeg -version
ffprobe -version
yt-dlp --version
cd data
```

The release check used yt-dlp 2026.11.23 for Binaural and 2026.3.17 for
Sphere360. The latter exposed the required four-channel stream. The dedicated
environment lets both run from one command. Keep `SPHERE360_YT_DLP` set when
changing directories. If it is unset, Sphere360 uses `yt-dlp` on PATH.
Local preparation and indexing can run without either downloader installation.
If a source lacks an accessible four-channel stream, supply an authorized local
original or the upstream parent files described below.
The smoke command checks actual downloads and decoding.

For a downloaded Hugging Face dataset, first obtain the
[matching SceneBind code checkout](https://github.com/shlizee/SceneBind)
and run the installation commands there. Then change into the downloaded
dataset directory in place of `cd data`. Both layouts include the same scripts. The source tables and
annotations are bundled locally in the checkout. After Hub publication,
the release can also be retrieved with a pinned dataset revision.

```bash
hf download uwneuroai/SceneBind-data --type dataset --revision DATA_COMMIT --local-dir local/annotations
```

Replace `DATA_COMMIT` with the pinned dataset revision. Use source media you are authorized to download.
Availability and served encodes can change. [YouTube terms](https://www.youtube.com/t/terms)

## Download and process train, val and test

From the directory containing the scripts, run the six-window smoke check
first. It selects one fixed annotated window per dataset and split, downloads
its original streams, and processes that same window. The full run traverses
all six source tables and fetches complete source videos. Use a local output
directory with room for the originals and prepared media.

```bash
bash reproduce_splits.sh smoke local
# To process every available window:
bash reproduce_splits.sh full local
```

The runner visits Binaural train, val and test, followed by Sphere360 train,
val and test. Under `local/smoke/` or `local/full/` it writes the following
outputs for each split.

| File or directory | Contents |
| --- | --- |
| `<dataset>_<split>_download.json` | YouTube ID to original video and audio file paths |
| `<dataset>_<split>_prepare.json` | Release sample ID to the successfully prepared files for that window |
| `<dataset>/originals/<youtube_id>/` | Full video and audio streams |
| `<dataset>/<split>/<sample_directory>/` | Binaural `audio.wav` and `frame.jpg`, or Sphere360 `foa.wav` and `panorama.mkv` |

A successful smoke run produces six one-entry preparation maps. For a full
run, the expected number of entries per preparation map is the **annotated
windows** count in the split table above. Missing originals and failed
extractions are reported by ID on stderr. The runner processes available
sources, attempts the remaining splits, and exits nonzero on any failure.
Rerun the affected split after recovering its original streams. Keep a
single-window retry in a separate output directory to preserve the full
split's map.

## Work with one split or a local source

```bash
python reproduce.py download binaural val --limit 1 --output local/example
python reproduce.py prepare binaural val --limit 1 --output local/example \
  --sources local/example/binaural_val_download.json
python reproduce.py download sphere360 test --limit 1 --output local/example
python reproduce.py prepare sphere360 test --limit 1 --output local/example \
  --sources local/example/sphere360_test_download.json
```

Use `--sample-id` on both commands to select a specific window. For example,
`--sample-id binaural:train:023552` selects a training window for a
single-sample download and replay.

Substitute `train`, `val` or `test`. Omit `--limit` for a complete split.
Download limits count unique source videos. Preparation limits count distinct
sample windows in manifest order. Downloads reuse local originals, select
stereo for Binaural and four-channel audio for Sphere360, and check the streams.
The download map keeps the original video and audio streams separate, e.g.
`{"-1A7u38nFnI":{"video":"original.mp4","audio":"original.webm"}}`.
A local full-length file with both streams is also accepted, e.g.
`{"-1A7u38nFnI":"original.mkv"}`. Each invocation writes a
map for its selection and reports missing inputs with a nonzero exit status.

Binaural preparation seeks in the original audio stream before decoding,
writes 48 kHz stereo PCM16 and saves the indexed RGB frame as JPEG with
quality 95. One original-stream replay from each split matched the archived
PCM samples and JPEG bytes exactly. Sphere360 preparation produces a panoramic video segment and four-channel WAV for a
renderer. To start from locally acquired upstream parent clips, supply
`video/<youtube_id>_<parent_start>.mp4` and
`audio/<youtube_id>_<parent_start>.wav` under a common directory. The command
converts absolute times to parent-relative offsets.

```bash
python reproduce.py prepare sphere360 test --limit 1 --output local \
  --parent-media local/sphere360-parents
```

To use the historical rendered inputs, point `index` to local directories
containing `Image/` and `Audio/`. Both files in a pair must exist under the
same root. The resulting Sphere360 map is keyed by `view_id`, as used by the
frozen hard pools. Binaural maps use `sample_id`.

```bash
python reproduce.py index sphere360 test --output local \
  --media-root local/base-renders --media-root local/test-augmented-renders
python reproduce.py index binaural train --output local --media-root local/binaural-pairs
```

For all three Sphere360 splits, use the base renders for train and validation
and include the extra frozen augmentation directory for test. The expected
index sizes for train, val and test are 142,572, 8,943 and 4,277 respectively.

```bash
for split in train val; do
  python reproduce.py index sphere360 "$split" --output local/views --media-root local/base-renders
done
python reproduce.py index sphere360 test --output local/views \
  --media-root local/base-renders --media-root local/test-augmented-renders
```

To join media to annotations, look up each JSONL row's `sample_id` in a
preparation map. For rendered Sphere360 evaluation, look up each event's
`view_id` in the index map. A panoramic window can correspond to many
rendered views.

## Reproduction coverage

On November 25, 2026, the six-window smoke command downloaded all twelve
original streams from YouTube and processed them from the staged Hub folder.
Each preparation key joined to its release annotation. All six audio windows
were two seconds long, with stereo PCM16 for Binaural and four channels for
Sphere360. The three JPEGs and three panoramic videos decoded successfully.
The full-split indexing check found every listed historical audio/image pair
across all six local archives. Live download coverage was sampled.

Binaural processing produces the model's stereo and RGB input pair. Validation
uses the mirror labels described above. For Sphere360, the public download
route produces the source panorama and first-order ambisonic audio. Exact
historical stereo and perspective images require the pre-rendered pairs. The
historical camera poses and renderer parity still need verification.

The media workflow ends at local inputs and annotations. Historical model
training additionally requires text and visual feature caches. In the code
checkout, `data/README.md` describes the loader layout and
`docs/HF_RELEASE.md` gives the maintainer commands for rebuilding and staging
the annotation files and download tables.
