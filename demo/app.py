# Demo code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Gradio entry point for the local demo and Hugging Face Space."""

from html import escape
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

if os.environ.get("SPACES_ZERO_GPU") == "1":
    import spaces
else:
    spaces = None

import gradio as gr

from scenebind.video import VIDEO_FPS, WINDOW_SECONDS, VideoInputError, video_window

if __package__:
    from . import operations as ops
    from .example_media import generate_examples
    from .examples import BUNDLED_CATALOGS, load_examples
    from .settings import SetupError, model, preload_models
else:
    import operations as ops
    from example_media import generate_examples
    from examples import BUNDLED_CATALOGS, load_examples
    from settings import SetupError, model, preload_models

LOG = logging.getLogger(__name__)
QUEUE = dict(concurrency_id="scenebind-model", concurrency_limit=1)
MEDIA = [*ops.AUDIO, *ops.IMAGE]

STYLES = """
/* Keep the layout width independent of the iframe's reported height. */
.gradio-container { width: 100%; max-width: 1180px !important; margin-inline: auto; }
#intro { padding: 1.1rem 0 0.6rem; }
#intro h1 { font-size: clamp(2.6rem, 6vw, 4.1rem); letter-spacing: -0.065em; margin: 0; }
#intro p { max-width: 48rem; margin: .45rem 0 1rem; }
#demo-links { margin-top: 1rem; }
.scenebind-examples { margin-bottom: .5rem; }
.scenebind-examples .grid-wrap { height: auto; min-height: 0; max-height: none; }
.scenebind-examples .thumbnail-item { aspect-ratio: 16 / 9; }
.scenebind-preview img { object-fit: contain !important; }
.scenebind-video video { width: 100%; aspect-ratio: 16 / 9; display: block; background: #000; }
.scenebind-window audio, .ranked-candidates audio { width: 100%; }
.ranked-candidates ol { list-style: none; padding: 0; display: grid; gap: .75rem; }
.ranked-candidates li { border: 1px solid var(--border-color-primary); border-radius: .6rem; padding: .75rem; }
.ranked-candidates h3, .ranked-candidates h4 { margin: 0 0 .45rem; }
.ranked-candidates img { display: block; width: 100%; height: auto; max-height: 210px; object-fit: contain; }
.ranked-candidates p { margin: .35rem 0; overflow-wrap: anywhere; }
.ranked-candidates dl { display: flex; flex-wrap: wrap; gap: .5rem 1.25rem; margin: .5rem 0 0; }
.ranked-candidates dt { color: var(--body-text-color-subdued); font-size: .8rem; }
.ranked-candidates dd { margin: 0; font-variant-numeric: tabular-nums; }
#grounding:has(#ground-mode input[value="Default"]:checked) .ground-custom,
#grounding:has(#ground-mode input[value="Custom"]:checked) .ground-default,
#grounding:has(#ground-direction input[value^="Location"]:checked) #ground-text,
#grounding:not(:has(#ground-direction input[value^="Location"]:checked)) #ground-location,
#grounding:has(#ground-modality input[value="Audio"]:checked) #ground-image,
#grounding:has(#ground-modality input[value="Image"]:checked) #ground-audio,
#grounding:has(#ground-mode input[value="Default"]:checked):has(#ground-modality input[value="Image"]:checked) #ground-start {
    display: none;
}
#retrieval-inputs:has(#retrieval-direction input[value^="Text"]:checked) #retrieval-media-query,
#retrieval-inputs:not(:has(#retrieval-direction input[value^="Text"]:checked)) #retrieval-text-query,
#retrieval-inputs:has(#retrieval-direction input[value$="Text"]:checked) #retrieval-media-candidates,
#retrieval-inputs:not(:has(#retrieval-direction input[value$="Text"]:checked)) #retrieval-text-candidates {
    display: none;
}
"""


def _callback(function, loader):
    def run(*values):
        try:
            return function(loader, *values)
        except (SetupError, ops.InputError) as exc:
            raise gr.Error(str(exc)) from exc
        except Exception as exc:
            LOG.exception("SceneBind demo request failed")
            raise gr.Error("SceneBind could not complete this request. Check the model setup and input files.") from exc
    if spaces is not None:
        return spaces.GPU(duration=30)(run)
    return run


def _example_picker(examples, label):
    if not examples:
        return

    return gr.Gallery(
        [(scene.image, scene.name) for scene in examples],
        label=label, columns=3,
        object_fit="contain", allow_preview=False, buttons=[], interactive=False,
        elem_classes=["scenebind-examples"],
    )


def _load_example(picker, examples, values, outputs):
    if picker is None:
        return

    def select(event: gr.SelectData):
        if not event.selected:
            return tuple(gr.skip() for _ in outputs)
        # Refresh media URLs when a preset is selected so they survive cache cleanup.
        return values(examples[event.index])

    picker.select(
        select, outputs=outputs, queue=False, api_visibility="private", show_progress="hidden",
    )


def _media_preview(image_label="Image preview", audio_label="Audio preview"):
    return [
        gr.Image(
            label=image_label, interactive=False, visible=False, height=240,
            buttons=["fullscreen"],
            elem_classes=["scenebind-preview"],
        ),
        gr.Audio(
            label=audio_label, interactive=False, visible=False, format=None,
            buttons=[], editable=False,
        ),
    ]


def _media_values(*paths):
    image = audio = None
    for path in paths:
        suffix = Path(path).suffix.lower() if path else ""
        if suffix in ops.IMAGE:
            image = path
        elif suffix in ops.AUDIO:
            audio = path
    return gr.update(value=image, visible=bool(image)), gr.update(value=audio, visible=bool(audio))


def _credit(label, url):
    if label.startswith(("http://", "https://")):
        return f"[Original recording]({label})"
    if label and url.startswith(("http://", "https://")):
        return f"[{label}]({url})"
    return label


def _credits(scenes):
    lines = []
    for scene in scenes:
        credits = [
            _credit(scene.source, scene.source_url),
            _credit(scene.license, scene.license_url),
            scene.changes,
        ]
        details = " · ".join(filter(None, credits))
        if details:
            lines.append(f"- **{scene.name}** · {details}")
    return "\n".join(lines)


def _clear_credit(files, credit):
    gr.on(
        [event for file in files for event in (file.upload, file.clear)],
        lambda: "", outputs=credit, queue=False, api_visibility="private", show_progress="hidden",
    )


def _watch_media(file, preview, callback=_media_values):
    gr.on(
        [file.upload, file.clear], callback, inputs=file, outputs=preview,
        queue=False, api_visibility="private", show_progress="hidden", trigger_mode="always_last",
    )


def _grounding(loader, examples):
    with gr.Tab("Grounding", elem_id="grounding"):
        picker = _example_picker(examples, "Grounding examples")
        gr.Radio(["Default", "Custom"], value="Default", label="Vocabulary", elem_id="ground-mode", interactive=True)
        with gr.Row():
            with gr.Column():
                with gr.Column(elem_classes=["ground-default"]):
                    audio = gr.File(label="Stereo audio", file_types=list(ops.AUDIO), elem_id="ground-audio")
                    image = gr.File(label="Image", file_types=list(ops.IMAGE), elem_id="ground-image")
                media = gr.File(label="Stereo audio or image", file_types=MEDIA, elem_classes=["ground-custom"])
                preview = _media_preview()
                credit = gr.Markdown()
            with gr.Column():
                start = gr.Number(label="Audio start (s)", value=0, minimum=0, maximum=300, elem_id="ground-start")
                with gr.Column(elem_classes=["ground-default"]):
                    modality = gr.Radio(
                        ["Audio", "Image", "Audio and image"], value="Audio and image",
                        label="Modality", elem_id="ground-modality",
                    )
                    banks = gr.CheckboxGroup(list(ops.VOCABULARIES), value=list(ops.VOCABULARIES), label="Label sets")
                    browse = gr.Button("Show slots", variant="primary")
                    slots = gr.Dataframe(
                        label="Predicted slots",
                        headers=["Modality", "Slot", "Label", "Azimuth", "Elevation", "Distance",
                                 "Confidence", "Label similarity"],
                        datatype=["str"] * 6 + ["number", "number"], interactive=False,
                    )
                    slot_status = gr.Markdown()
                with gr.Column(elem_classes=["ground-custom"]):
                    operation = gr.Radio(
                        ["Text → location", "Location → text"], value="Text → location",
                        label="Query type", elem_id="ground-direction",
                    )
                    query = gr.Textbox(label="Object or sound", placeholder="A dog barking", elem_id="ground-text")
                    with gr.Column(elem_id="ground-location"):
                        with gr.Row():
                            azimuth = gr.Dropdown(
                                [(ops.AZIMUTH[i], i) for i in ops.FORWARD_AZIMUTH],
                                label="Forward azimuth", value=None,
                            )
                            elevation = gr.Dropdown(list(zip(ops.ELEVATION, range(len(ops.ELEVATION)))),
                                                    label="Elevation", value=None)
                            distance = gr.Dropdown(list(zip(ops.DISTANCE, range(len(ops.DISTANCE)))),
                                                   label="Distance", value=None)
                        custom = gr.Textbox(
                            label="Candidate labels", placeholder="dog, traffic, speech",
                            info="Enter comma-separated labels to name the matching slots.",
                        )
                    run = gr.Button("Find slots", variant="primary")
                    output = gr.Dataframe(
                        label="Matching slots",
                        headers=["Slot", "Label", "Azimuth", "Elevation", "Distance", "Confidence", "Score"],
                        datatype=["number", "str", "str", "str", "str", "number", "number"],
                        interactive=False,
                    )
                    status = gr.Markdown()
        _load_example(
            picker, examples,
            lambda scene: (
                scene.audio, scene.image, scene.audio, "Text → location", scene.query, None, None, None, "",
                scene.start, None, "", None, "",
                *_media_values(scene.image, scene.preview_audio or scene.audio), _credits([scene]),
            ),
            [audio, image, media, operation, query, azimuth, elevation, distance, custom, start,
             slots, slot_status, output, status, *preview, credit],
        )
        gr.on(
            [audio.upload, audio.clear, image.upload, image.clear], _media_values,
            inputs=[image, audio], outputs=preview, queue=False, api_visibility="private",
            show_progress="hidden", trigger_mode="always_last",
        )
        _watch_media(media, preview)
        _clear_credit([audio, image, media], credit)
        browse.click(
            _callback(ops.grounding_slots, loader), inputs=[audio, image, modality, banks, start],
            outputs=[slots, slot_status], api_name="ground_slots", **QUEUE,
        )
        legacy_vocabulary = gr.Radio(["Custom", *ops.VOCABULARIES], value="Custom", label="Vocabulary", visible=False)
        run.click(
            _callback(ops.grounding_categories, loader),
            inputs=[media, operation, query, azimuth, elevation, distance, legacy_vocabulary, custom, start],
            outputs=[output, status], api_name="ground_categories", **QUEUE,
        )
        legacy_coordinates = [
            gr.Number(label=label, visible=False)
            for label in ("Azimuth (°)", "Elevation (°)", "Distance (m)")
        ]
        gr.Button(visible=False).click(
            _callback(ops.grounding, loader), inputs=[media, operation, query, *legacy_coordinates, custom, start],
            outputs=[output, status], api_name="ground", **QUEUE,
        )


def _candidate_selection(files, selected=0):
    choices = [(f"{i + 1}. {Path(path).name}", str(i)) for i, path in enumerate(files or [])]
    return (
        gr.update(choices=choices, value=str(selected) if choices else None, visible=len(choices) > 1),
        *_media_values(files[selected] if files else None),
    )


def _ranked_candidate_cards(player, ranked, names):
    cards = []
    for (rank, filename, modality, score, global_score, slot_score), entry in ranked:
        if modality == "text":
            title = f"#{rank}"
            media = f"<p>{escape(entry)}</p>"
        else:
            title = f"#{rank} · {escape(names.get(filename, filename))}"
            src = _media_src(player, entry)
            if modality == "image":
                media = f'<img src="{src}" alt="{escape(names.get(filename, filename))}">'
            else:
                media = f'<audio controls preload="metadata" src="{src}" aria-label="{title}"></audio>'
        metrics = "".join(
            f"<div><dt>{label}</dt><dd>{value:.4f}</dd></div>"
            for label, value in (("Ranking score", score), ("Global", global_score), ("Slot", slot_score))
            if value is not None
        )
        cards.append(f"<li><h4>{title}</h4>{media}<dl>{metrics}</dl></li>")
    return f"<h3>Ranked candidates</h3><ol>{''.join(cards)}</ol>"


def _retrieval(loader, catalog):
    with gr.Tab("Retrieval"):
        examples = [scene for scene in catalog if "retrieve" in scene.tasks][:ops.MAX_CANDIDATES]
        by_name = {scene.name: scene for scene in catalog}
        names = {Path(path).name: scene.name for scene in catalog for path in (scene.audio, scene.image)}
        picker = _example_picker(examples, "Retrieval examples")
        with gr.Row():
            with gr.Column(elem_id="retrieval-inputs"):
                direction = gr.Radio(
                    choices=list(ops.RETRIEVAL_PAIRS), value="Audio → Image", label="Retrieval direction",
                    elem_id="retrieval-direction",
                )
                with gr.Column(elem_id="retrieval-text-query"):
                    query = gr.Textbox(
                        label="Text query", placeholder="A bus drives past", lines=3,
                        info="Optional spatial lines use object | azimuth (°) | elevation (°) | distance (m).",
                    )
                with gr.Column(elem_id="retrieval-media-query"):
                    source = gr.File(label="Audio query", file_types=MEDIA, type="filepath")
                    source_preview = _media_preview("Query image", "Query audio")
                with gr.Column(elem_id="retrieval-media-candidates"):
                    candidates = gr.File(
                        label="Image candidates", file_types=MEDIA, type="filepath", file_count="multiple",
                    )
                    candidate = gr.Dropdown(label="Preview a candidate", visible=False)
                    candidate_preview = _media_preview("Candidate image", "Candidate audio")
                with gr.Column(elem_id="retrieval-text-candidates"):
                    captions = gr.Textbox(
                        label="Text candidates", lines=4, max_lines=8,
                        info=f"Enter one caption per line, up to {ops.MAX_CANDIDATES}.",
                    )
                credit = gr.Markdown()
            with gr.Column():
                run = gr.Button("Rank candidates", variant="primary")
                results = gr.HTML(elem_classes=["ranked-candidates"], js_on_load=None)
                output = gr.Dataframe(
                    label="Ranked candidates", visible=False,
                    headers=["Rank", "Candidate", "Modality", "Ranking score", "Global", "Slot"],
                    datatype=["number", "str", "str", "number", "number", "number"], interactive=False,
                )
        selected = gr.State()
        preset_outputs = [
            query, source, candidates, captions, results, *source_preview, candidate, *candidate_preview, credit,
        ]

        def load_inputs(mode, index):
            source_type, target_type = ops.RETRIEVAL_PAIRS[mode]
            scene = examples[index] if index is not None else None
            query_text = (scene.retrieval_query or scene.caption) if scene and source_type == "text" else ""
            query_media = getattr(scene, source_type) if scene and source_type != "text" else None
            pool = ()
            if scene:
                pool = tuple(by_name[name] for name in scene.candidates) if scene.candidates else tuple(examples)
            pool = pool[:ops.MAX_CANDIDATES]
            files = [getattr(item, target_type) for item in pool] if target_type != "text" else []
            text_pool = "\n".join(item.caption for item in pool) if target_type == "text" else ""
            selected_candidate = pool.index(scene) if scene in pool else 0
            return (
                query_text, gr.update(value=query_media, label=f"{source_type.title()} query"),
                gr.update(value=files or None, label=f"{target_type.title()} candidates"), text_pool,
                "", *_media_values(query_media), *_candidate_selection(files, selected_candidate),
                _credits(dict.fromkeys([scene, *pool])) if scene else "",
            )

        if picker is not None:
            def select_example(mode, event: gr.SelectData):
                if not event.selected:
                    return tuple(gr.skip() for _ in [selected, *preset_outputs])
                return event.index, *load_inputs(mode, event.index)

            picker.select(
                select_example, inputs=direction, outputs=[selected, *preset_outputs],
                queue=False, api_visibility="private", show_progress="hidden",
            )
        direction.change(
            load_inputs, inputs=[direction, selected], outputs=preset_outputs,
            queue=False, api_visibility="private", show_progress="hidden", trigger_mode="always_last",
        )
        _watch_media(source, source_preview)
        _watch_media(candidates, [candidate, *candidate_preview], _candidate_selection)
        _clear_credit([source, candidates], credit)

        def preview_candidate(files, index):
            position = int(index) if index is not None else -1
            return _media_values(files[position] if files and 0 <= position < len(files) else None)

        candidate.input(
            preview_candidate, inputs=[candidates, candidate], outputs=candidate_preview,
            queue=False, api_visibility="private", show_progress="hidden", trigger_mode="always_last",
        )
        def rank_for_browser(model_loader, *values):
            return _ranked_candidate_cards(results, ops.cross_modal_rankings(model_loader, *values), names)

        inputs = [direction, query, source, candidates, captions]
        run.click(
            _callback(rank_for_browser, loader), inputs=inputs,
            outputs=results, api_visibility="private", **QUEUE,
        )
        gr.Button(visible=False).click(
            _callback(ops.cross_modal_retrieval, loader), inputs=inputs,
            outputs=output, api_name="retrieve_cross_modal", **QUEUE,
        )
        gr.Button(visible=False).click(
            _callback(ops.retrieval, loader), inputs=[query, source, candidates],
            outputs=output, api_name="retrieve", **QUEUE,
        )


def _media_src(player, path):
    cached = player.move_resource_to_block_cache(path)
    return f"gradio_api/file={quote(cached, safe='/')}"


def _video_value(player, path, start=0):
    if not path:
        return ""
    src = f"{_media_src(player, path)}#t={start:g}"
    return f'<video controls playsinline preload="metadata" src="{src}"></video>'


def _window_value(player, path):
    if not path:
        return ""
    src = _media_src(player, path)
    return (
        '<span>Stereo scoring window</span>'
        f'<audio aria-label="Stereo scoring window" controls preload="metadata" src="{src}"></audio>'
    )


def _video_panel(label):
    file = gr.File(label=label, file_types=list(ops.VIDEO), type="filepath")
    video = gr.HTML(elem_classes=["scenebind-video"], js_on_load=None)
    audio = gr.HTML(elem_classes=["scenebind-window"], js_on_load=None)
    credit = gr.Markdown()
    return file, video, audio, credit


def _video_audio_preview(path, offset, audio):
    if not path:
        return ""
    with TemporaryDirectory(prefix="scenebind-preview-") as temp:
        _, wav = video_window(path, offset, Path(temp), preview=True)
        return _window_value(audio, wav)


def _watch_video(file, video, audio, credit, start):
    def preview_video(path, offset):
        try:
            offset = ops.start_time(offset)
            return _video_value(video, path, offset), _video_audio_preview(path, offset, audio)
        except (VideoInputError, ops.InputError) as exc:
            gr.Warning(str(exc))
            return _video_value(video, path), ""

    gr.on(
        [file.upload, file.clear], preview_video, inputs=[file, start], outputs=[video, audio],
        queue=False, api_visibility="private", show_progress="hidden", trigger_mode="always_last",
    )
    _clear_credit([file], credit)


def _generation(loader, examples):
    with gr.Tab("Gen Score"):
        picker = _example_picker(examples, "Gen Score examples")
        with gr.Row():
            with gr.Column():
                generated, gen_video, gen_audio, gen_credit = _video_panel("Generated video")
            with gr.Column():
                reference, ref_video, ref_audio, ref_credit = _video_panel("Reference video (optional)")
        with gr.Row():
            caption = gr.Textbox(label="Caption (optional)", placeholder="A bell rings beside a cyclist")
            start = gr.Number(label="Window start (s)", value=0, minimum=0, maximum=300)
        gr.Markdown(
            f"Scores use {WINDOW_SECONDS} seconds of audio and the best visual match at {VIDEO_FPS} fps. "
            "Select a visual score to seek both videos."
        )
        run = gr.Button("Score videos", variant="primary")
        headers = ["Pair", "Global", "Slot", "Spatial", "Combined"]
        output = gr.Dataframe(
            label="Video scores", headers=[*headers, "Best frame (s)"],
            datatype=["str", *["number"] * 5], interactive=False,
        )
        status = gr.Markdown()
        _load_example(
            picker, examples,
            lambda scene: (
                scene.video, scene.reference, scene.caption, scene.start, None, "",
                _video_value(gen_video, scene.video, scene.start), _video_value(ref_video, scene.reference, scene.start),
                _window_value(gen_audio, scene.preview_audio or scene.audio),
                _window_value(ref_audio, scene.reference_audio),
                _credits([scene]), _credit(scene.reference_source, scene.reference_url),
            ),
            [generated, reference, caption, start, output, status, gen_video, ref_video,
             gen_audio, ref_audio, gen_credit, ref_credit],
        )
        _watch_video(generated, gen_video, gen_audio, gen_credit, start)
        _watch_video(reference, ref_video, ref_audio, ref_credit, start)

        def change_window(offset, generated_path, reference_path):
            def seek(player, path, audio):
                try:
                    return _video_value(player, path, offset), _video_audio_preview(path, offset, audio)
                except VideoInputError as exc:
                    gr.Warning(str(exc))
                    return gr.skip(), ""

            offset = ops.start_time(offset)
            return (*seek(gen_video, generated_path, gen_audio), *seek(ref_video, reference_path, ref_audio), None, "")

        start.input(
            change_window, inputs=[start, generated, reference],
            outputs=[gen_video, gen_audio, ref_video, ref_audio, output, status],
            queue=False, api_visibility="private", show_progress="hidden", trigger_mode="always_last",
        )
        inputs = [generated, reference, caption, start]
        run.click(
            _callback(ops.generation_video, loader), inputs=inputs, outputs=[output, status],
            api_name="gen_score_video", **QUEUE,
        )
        def seek_best_frame(generated_path, reference_path, event: gr.SelectData):
            time = event.row_value[-1] if event.row_value else None
            if not isinstance(time, (int, float)):
                return gr.skip(), gr.skip()
            return _video_value(gen_video, generated_path, time), _video_value(ref_video, reference_path, time)

        output.select(
            seek_best_frame, inputs=[generated, reference], outputs=[gen_video, ref_video], queue=False,
            api_visibility="private", show_progress="hidden", trigger_mode="always_last",
        )
        legacy_output = gr.Dataframe(
            label="Video scores", headers=headers, datatype=["str", *["number"] * 4], visible=False,
        )
        gr.Button(visible=False).click(
            _callback(ops.generation, loader), inputs=inputs, outputs=[legacy_output, status],
            api_name="gen_score", **QUEUE,
        )


def _localization(loader, examples):
    with gr.Tab("AV Localization"):
        picker = _example_picker(examples, "AV Localization examples")
        with gr.Row():
            with gr.Column():
                image = gr.File(label="Matching frame", file_types=list(ops.IMAGE), type="filepath")
                image_preview, audio_preview = _media_preview()
                audio = gr.File(label="Stereo audio", file_types=list(ops.AUDIO), type="filepath")
                credit = gr.Markdown()
            with gr.Column():
                start = gr.Number(label="Audio start (s)", value=0, minimum=0, maximum=300)
                run = gr.Button("Locate sounding region", variant="primary")
                overlay = gr.Image(label="Sounding region", interactive=False)
                mask = gr.Image(label="Mask", interactive=False)
        _load_example(
            picker, examples,
            lambda scene: (
                scene.audio, scene.image, scene.start, None, None,
                *_media_values(scene.image, scene.preview_audio or scene.audio), _credits([scene]),
            ),
            [audio, image, start, overlay, mask, image_preview, audio_preview, credit],
        )

        def show_image(path):
            return _media_values(path)[0]

        def play_audio(path):
            return _media_values(path)[1]

        _watch_media(image, image_preview, show_image)
        _watch_media(audio, audio_preview, play_audio)
        _clear_credit([audio, image], credit)
        run.click(
            _callback(ops.localization, loader), inputs=[audio, image, start],
            outputs=[overlay, mask], api_name="localize_av", **QUEUE,
        )


def build_demo(loader=model, examples=()):
    with gr.Blocks(title="SceneBind", delete_cache=(600, 3600), analytics_enabled=False) as app:
        gr.Markdown(
            "# SceneBind\n"
            "Ground objects and sounds, rank candidates, score generated video, and localize sounding regions.\n\n"
            "**Use headphones to hear stereo and binaural spatial cues.**",
            elem_id="intro",
        )
        _grounding(loader, [scene for scene in examples if "ground" in scene.tasks])
        _retrieval(loader, examples)
        _generation(loader, [scene for scene in examples if "gen_score" in scene.tasks])
        _localization(loader, [scene for scene in examples if "localize_av" in scene.tasks])
        gr.Markdown("[Paper](https://arxiv.org/abs/2607.15265) · [Project](https://scenebind.github.io/)",
                    elem_id="demo-links")
    return app.queue(max_size=12)


def main():
    examples = load_examples()
    loader = preload_models().__getitem__ if spaces is not None else model
    with TemporaryDirectory(prefix="scenebind-examples-") as generated:
        if not examples:
            assets = Path(__file__).resolve().parent / "assets"
            for name in BUNDLED_CATALOGS:
                catalog = assets / name
                if (catalog / "examples.json").is_file():
                    examples.extend(load_examples(catalog))
            if not examples:
                generate_examples(generated)
                examples = load_examples(generated)
        build_demo(loader=loader, examples=examples).launch(
            css=STYLES, max_file_size="64mb",
            allowed_paths=sorted({path for scene in examples for path in scene.media_paths()}),
            server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"),
        )


if __name__ == "__main__":
    main()
