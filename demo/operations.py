# Demo code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Input handling and SceneBind operations for the demo."""

from dataclasses import asdict
import json
import math
from pathlib import Path

from soundfile import LibsndfileError

from scenebind import SpatialQuery
from scenebind.video import VIDEO_FORMATS, VideoInputError

AUDIO = (".wav", ".flac", ".ogg", ".mp3")
IMAGE = (".jpg", ".jpeg", ".png", ".webp")
VIDEO = VIDEO_FORMATS
MAX_CANDIDATES = 8
MAX_TEXT = 500
RETRIEVAL_PAIRS = {
    f"{source.title()} → {target.title()}": (source, target)
    for source, target in (
        ("audio", "image"), ("image", "audio"), ("audio", "text"),
        ("text", "audio"), ("image", "text"), ("text", "image"),
    )
}


class InputError(ValueError):
    """An actionable problem with a user input."""


def start_time(value):
    if value is None or not math.isfinite(value) or not 0 <= value <= 300:
        raise InputError("Start time must be between 0 and 300 seconds.")
    return value


def text_input(value):
    value = (value or "").strip()
    if len(value) > MAX_TEXT:
        raise InputError(f"Text must be at most {MAX_TEXT} characters.")
    return value


def encode_media(model, path, start=0):
    suffix = Path(path).suffix.lower()
    if suffix in AUDIO:
        try:
            return model.encode_audio(path, start_sec=start_time(start))
        except (ValueError, LibsndfileError) as exc:
            raise InputError("Use decodable stereo audio with the requested start inside the clip.") from exc
    if suffix in IMAGE:
        try:
            return model.encode_image(path)
        except OSError as exc:
            raise InputError("The image could not be decoded.") from exc
    raise InputError("Upload a supported audio or image file.")


def _custom_labels(value):
    labels = [label.strip() for label in text_input(value).split(",") if label.strip()]
    if not 1 <= len(labels) <= 12:
        raise InputError("Enter one to twelve comma-separated candidate labels.")
    return labels


def grounding(loader, media, operation, query, azimuth, elevation, distance, vocabulary, start):
    spatial = None
    labels = ()
    if operation == "Location → text":
        try:
            spatial = SpatialQuery.from_coordinates(
                azimuth_deg=azimuth, elevation_deg=elevation, distance_m=distance,
            )
        except ValueError as exc:
            raise InputError("Use azimuth −180° to 180°, elevation −90° to 90°, or a nonnegative distance.") from exc
        labels = _custom_labels(vocabulary)
    return _grounding(loader, media, operation, query, spatial, labels, start)


def grounding_categories(loader, media, operation, query, azimuth, elevation, distance, vocabulary, custom, start):
    spatial = None
    labels = ()
    if operation == "Location → text":
        values = (azimuth, elevation, distance)
        axes = (FORWARD_AZIMUTH, range(len(ELEVATION)), range(len(DISTANCE)))
        if any(value is not None and value not in axis for value, axis in zip(values, axes)):
            raise InputError("Choose a supported azimuth, elevation or distance category.")
        spatial = SpatialQuery(*(int(value) if value is not None else None for value in values))
        if vocabulary == "Custom":
            labels = _custom_labels(custom)
        else:
            try:
                labels = VOCABULARIES[vocabulary]
            except KeyError as exc:
                raise InputError("Choose AudioCaps / AudioSet, COCO or Custom.") from exc
    return _grounding(loader, media, operation, query, spatial, labels, start)


def _grounding(loader, media, operation, query, spatial, labels, start):
    if not media:
        raise InputError("Upload stereo audio or an image.")
    if operation == "Text → location":
        query = text_input(query)
        if not query:
            raise InputError("Describe the object or sound to locate.")
    elif operation != "Location → text":
        raise InputError("Choose a grounding direction.")
    elif spatial == SpatialQuery():
        raise InputError("Choose at least one spatial category.")
    encoder = loader("ground")
    scene = encode_media(encoder, media, start)
    if operation == "Text → location":
        hits = encoder.ground(scene, query)
    else:
        hits = encoder.perceive(scene, spatial, vocabulary=labels)
    rows = []
    for hit in hits[:10]:
        rows.append([
            hit.slot_index, hit.label or (query if operation == "Text → location" else ""),
            *_spatial_labels(hit.spatial),
            round(hit.confidence, 4), round(hit.score, 4),
        ])
    return rows, "" if rows else "No matching slot passed the confidence and similarity checks."


def _spatial_labels(where):
    return [
        names[index] if index is not None else ""
        for names, index in zip((AZIMUTH, ELEVATION, DISTANCE), (where.azimuth, where.elevation, where.distance))
    ]


def grounding_slots(loader, audio, image, modality, vocabulary, start):
    inputs = {
        "Audio": ((audio, AUDIO, "Audio", "A"),),
        "Image": ((image, IMAGE, "Image", "V"),),
        "Audio and image": ((audio, AUDIO, "Audio", "A"), (image, IMAGE, "Image", "V")),
    }
    if modality not in inputs:
        raise InputError("Choose audio, image, or both.")
    if not vocabulary or any(name not in VOCABULARIES for name in vocabulary):
        raise InputError("Choose AudioCaps / AudioSet, COCO, or both.")
    labels = tuple(dict.fromkeys(label for name in vocabulary for label in VOCABULARIES[name]))
    selected = inputs[modality]
    for path, extensions, name, _ in selected:
        if not path or Path(path).suffix.lower() not in extensions:
            raise InputError(f"Upload a supported {name.lower()} file.")
    encoder = loader("ground")
    scenes = [encode_media(encoder, path, start) for path, *_ in selected]
    groups = encoder.label_slots(scenes, vocabulary=labels)
    rows = [
        [name, f"{prefix}{hit.slot_index}", hit.label, *_spatial_labels(hit.spatial),
         round(hit.confidence, 4), round(hit.score, 4)]
        for (_, _, name, prefix), hits in zip(selected, groups)
        for hit in hits
    ]
    empty = [name for (_, _, name, _), hits in zip(selected, groups) if not hits]
    return rows, f"No slots above 0.05 confidence for {', '.join(empty).lower()}." if empty else ""


def localization(loader, audio, image, start):
    from PIL import Image

    if not audio or not image:
        raise InputError("Upload stereo audio and its matching image frame.")
    if Path(audio).suffix.lower() not in AUDIO or Path(image).suffix.lower() not in IMAGE:
        raise InputError("Use a supported audio and image file.")
    try:
        with Image.open(image) as source:
            frame = source.convert("RGB")
        result = loader("ground").localize_av(audio, frame, start_sec=start_time(start))
    except (ValueError, OSError, LibsndfileError) as exc:
        raise InputError("Use decodable stereo audio and an RGB frame.") from exc
    mask = Image.fromarray((result.mask.numpy() * 255).astype("uint8"))
    tint = Image.new("RGB", frame.size, "#ffba41")
    overlay = Image.composite(Image.blend(frame, tint, 0.48), frame, mask)
    return overlay, mask


AZIMUTH = (
    "Behind", "−170° to −150°", "−150° to −120°", "−120° to −90°", "−90° to −60°",
    "−60° to −30°", "−30° to −10°", "−10° to 10°", "10° to 30°", "30° to 60°",
    "60° to 90°", "90° to 120°", "120° to 150°", "150° to 170°",
)
ELEVATION = ("−90° to −30°", "−30° to −10°", "−10° to 10°", "10° to 30°", "30° to 90°")
DISTANCE = ("Under 1.5 m", "1.5–5 m", "5–10 m", "10 m or farther")
FORWARD_AZIMUTH = range(4, 11)
VOCABULARIES = {
    name: tuple(data["labels"])
    for name, data in json.loads(Path(__file__).with_name("vocabularies.json").read_text(encoding="utf-8")).items()
}


def retrieval(loader, query_text, query_file, files):
    query_text = text_input(query_text)
    if bool(query_text) == bool(query_file):
        raise InputError("Provide either a text query or a query file.")
    if not files or len(files) > MAX_CANDIDATES:
        raise InputError(f"Upload between one and {MAX_CANDIDATES} candidates.")
    encoder = loader("retrieval")
    query = encoder.encode_text(query_text) if query_text else encode_media(encoder, query_file)
    return [
        row for row, _ in _rank_candidates(
            encoder, query, files, lambda path: encode_media(encoder, path), lambda path: Path(path).name,
        )
    ]


def _retrieval_text(value):
    lines = [line.strip() for line in text_input(value).splitlines() if line.strip()]
    if not lines:
        raise InputError("Provide a text query.")
    clauses = []
    for line in lines[1:]:
        try:
            label, azimuth, elevation, distance = (part.strip() for part in line.split("|"))
            spatial = SpatialQuery.from_coordinates(
                azimuth_deg=float(azimuth), elevation_deg=float(elevation), distance_m=float(distance),
            )
            if not label:
                raise ValueError("Missing object name")
        except ValueError as exc:
            raise InputError("Use object | azimuth (°) | elevation (°) | distance (m) for each spatial line.") from exc
        clauses.append((label, spatial))
    return lines[0], clauses


def cross_modal_retrieval(loader, *inputs):
    return [row for row, _ in cross_modal_rankings(loader, *inputs)]


def cross_modal_rankings(loader, direction, query_text, query_file, files, captions):
    if direction not in RETRIEVAL_PAIRS:
        raise InputError("Choose a retrieval direction.")
    source, target = RETRIEVAL_PAIRS[direction]
    entries = (
        [text_input(line) for line in (captions or "").splitlines() if line.strip()]
        if target == "text" else files
    )
    if not entries or len(entries) > MAX_CANDIDATES:
        raise InputError(f"Provide between one and {MAX_CANDIDATES} {target} candidates.")
    query_value = text_input(query_text) if source == "text" else query_file
    if not query_value:
        raise InputError(f"Provide a {source} query.")

    def validate_media(value, modality):
        suffixes = AUDIO if modality == "audio" else IMAGE
        if modality != "text" and Path(value).suffix.lower() not in suffixes:
            raise InputError(f"Use a supported {modality} file for {direction} retrieval.")

    validate_media(query_value, source)
    for value in entries:
        validate_media(value, target)
    encoder = loader("retrieval")
    if source == "text":
        caption, clauses = _retrieval_text(query_value)
        query = encoder.encode_text(caption, clauses=clauses)
    else:
        query = encode_media(encoder, query_value)
    if target == "text":
        return _rank_candidates(encoder, query, entries, encoder.encode_text, str)
    return _rank_candidates(
        encoder, query, entries, lambda path: encode_media(encoder, path), lambda path: Path(path).name,
    )


def _rank_candidates(encoder, query, entries, encode, label):
    candidates = {str(i): encode(value) for i, value in enumerate(entries)}
    results = []
    for position, row in enumerate(encoder.retrieve(query, candidates), 1):
        entry = entries[int(row.sample_id)]
        values = [
            position, label(entry), candidates[row.sample_id].modality,
            round(row.score, 4), round(row.global_score, 4),
            round(row.slot_score, 4) if row.slot_score is not None else None,
        ]
        results.append((values, entry))
    return results


def generation_video(loader, generated, reference, caption, start):
    if not generated:
        raise InputError("Upload a generated video.")
    start = start_time(start)
    caption = text_input(caption)
    try:
        scores = loader("retrieval").score_video(
            generated, reference=reference or None, caption=caption or None, start_sec=start,
        )
    except VideoInputError as exc:
        raise InputError(str(exc)) from exc
    if not scores:
        raise InputError("For a video without stereo audio, provide a caption or reference video.")
    status = ""
    if "a_v" not in scores:
        status = "The generated video has no stereo track in this window."
    elif reference and "a_a" not in scores:
        status = "The reference has no stereo track in this window. The A–A score is unavailable."
    rows = [
        [
            ("Reference " if pair.startswith("ref_") else "") + pair.removeprefix("ref_").upper().replace("_", "–"),
            *[round(value, 4) for value in asdict(result.score).values()],
            round(result.frame_time_sec, 3) if result.frame_time_sec is not None else None,
        ]
        for pair, result in scores.items()
    ]
    return rows, status


def generation(loader, generated, reference, caption, start):
    rows, status = generation_video(loader, generated, reference, caption, start)
    return [row[:-1] for row in rows if not row[0].startswith("Reference ")], status
