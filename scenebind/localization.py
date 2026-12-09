# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Localize sounding regions with the SceneBind paper's AVLoc scoring path."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ._engine.datasets.spatial_bins import DETR_ELEV_BIN_EDGES
from .types import AVLocalization


# The camera projection and thresholds come from the historical SpaSet
# AVLoc evaluator, retained in the paper's first-party implementation.
AZIMUTH = np.array([180, -160, -135, -105, -75, -45, -20, 0, 20, 45, 75, 105, 135, 160], np.float32)
AUDIO_AZIMUTH = np.where(np.abs(AZIMUTH) > 90, AZIMUTH - np.sign(AZIMUTH) * 90, AZIMUTH)
ELEVATION = np.array([(lo + hi) / 2 for lo, hi in zip(DETR_ELEV_BIN_EDGES, DETR_ELEV_BIN_EDGES[1:])], np.float32)
DISTANCE_WIDTHS = np.array([0.15, 0.125, 0.10, 0.08], np.float32)
GRID = (np.arange(72, dtype=np.float32) + 0.5) / 72
KERNEL = np.ones((3, 3), dtype=np.uint8)


def _normalize(values):
    values = np.asarray(values, dtype=np.float32)
    lo, hi = float(values.min()), float(values.max())
    return (values - lo) / (hi - lo) if hi > lo + 1e-8 else np.zeros_like(values)


def _normalize_or(values, fallback):
    normalized = _normalize(values)
    return normalized if normalized.max() > 1e-8 else _normalize(fallback)


def _blur(values, x, y=None):
    return cv2.GaussianBlur(np.asarray(values, dtype=np.float32), (0, 0), x, sigmaY=x if y is None else y)


def _axes(azimuth, elevation):
    return np.clip([0.5 + azimuth / 120, 0.5 - elevation / 90], 0, 1)


def _gaussian(center, sigma_x, sigma_y=None):
    sigma_y = sigma_x if sigma_y is None else sigma_y
    x = (GRID - center[0]) / sigma_x
    y = (GRID - center[1]) / sigma_y
    return np.exp(-0.5 * (x[None, :] ** 2 + y[:, None] ** 2))


def _local_mean(probabilities, centers, *, circular=False):
    peak = int(probabilities.argmax())
    indices = np.arange(peak - 1, peak + 2)
    if circular:
        indices %= len(centers)
    else:
        indices = indices[(indices >= 0) & (indices < len(centers))]
    local = probabilities[indices]
    mass = float(local.sum())
    center = float(local @ centers[indices] / mass) if mass > 1e-8 else float(centers[peak])
    return center, mass


def _audio_guide(slot):
    azimuth, a_mass = _local_mean((slot.azimuth.float() / 0.45).softmax(0).numpy(), AUDIO_AZIMUTH, circular=True)
    elevation, e_mass = _local_mean((slot.elevation.float() / 0.60).softmax(0).numpy(), ELEVATION)
    sigma = float((slot.distance.float() / 0.75).softmax(0).numpy() @ DISTANCE_WIDTHS)
    scale = 1.12 + 0.36 * (1 - np.sqrt(a_mass * e_mass))
    return _gaussian(_axes(azimuth, elevation), sigma * 0.95 * scale, sigma * 1.12 * scale)


def _centroid(values):
    weights = values.astype(np.float64) - float(values.min())
    mass = float(weights.sum())
    if mass <= 1e-8:
        y, x = np.unravel_index(weights.argmax(), weights.shape)
        return np.array([GRID[x], GRID[y]])
    return np.array([weights.sum(axis=0) @ GRID, weights.sum(axis=1) @ GRID]) / mass


def _av_guide(visual, audio):
    visual, audio = _normalize(visual), _normalize(audio)
    vc, ac = _centroid(visual), _centroid(audio)
    overlap = visual * audio
    center = _centroid(overlap) if overlap.sum() > 1e-8 else (vc + ac) / 2
    separation = float(np.linalg.norm(vc - ac))
    center_sigma = float(np.clip(0.075 + 0.32 * separation, 0.075, 0.16))
    bridge_sigma = float(np.clip(0.060 + 0.26 * separation, 0.060, 0.14))
    bridges = [
        _gaussian((1 - t) * center + t * endpoint, bridge_sigma)
        for endpoint in (vc, ac) for t in np.linspace(0.18, 1, 6, dtype=np.float32)
    ]
    bridge = _normalize(np.maximum.reduce([_gaussian(center, center_sigma), *bridges]))
    envelope = np.maximum(_normalize(_blur(visual, 0.9)), _normalize(_blur(audio, 0.9)))
    return _normalize(_blur(envelope ** 0.76 * (0.46 + 0.54 * bridge) ** 0.64, 1.10))


def _close(binary, *, dilate=False):
    closed = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL)
    return cv2.dilate(closed, KERNEL) if dilate else closed


def _seed_component(binary, seed, score):
    count, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    label = labels[seed]
    if label == 0:
        label = 1 + int(np.bincount(labels.ravel(), weights=score.ravel(), minlength=count)[1:].argmax())
    return labels == label


def _guided_heatmap(visual, guide):
    visual = _normalize(visual)
    guide = _normalize(cv2.resize(guide, visual.shape[::-1], interpolation=cv2.INTER_LINEAR))
    overlap = visual * guide
    smooth = _normalize(_blur(visual, 0.9))
    support = np.clip((_normalize(_blur(guide, 2.2, 2.6)) - 0.03) / 0.97, 0, 1)
    gate = _normalize(_blur(support, 0.85, 1.0)) ** 0.95
    gate = _normalize_or(gate * guide ** 0.55, gate)
    fallback = _normalize_or(smooth * (0.4 + 0.6 * gate), smooth)
    seed_map = _blur(overlap, 0.8)
    if seed_map.max() <= 1e-8:
        seed_map = smooth * gate
    seed = np.unravel_index(seed_map.argmax(), seed_map.shape)

    audio_region = _seed_component(_close(gate >= 0.10, dilate=True), seed, seed_map)
    audio_focus = _normalize(_blur(audio_region, 1.2)) if audio_region is not None else 1.0
    region = _normalize_or(smooth * (0.28 + 0.72 * audio_focus), fallback)
    visual_region = _normalize(_blur(smooth, 0.55))
    visual_binary = visual_region >= 0.34 * max(float(visual_region.max()), 1e-8)
    selected = _seed_component(_close(visual_binary), seed, seed_map)
    visual_focus = _normalize(_blur(selected, 0.8)) if selected is not None else 1.0
    pair = _normalize_or(_blur(region * (0.18 + 0.82 * visual_focus) * (0.38 + 0.62 * gate), 0.6), fallback)
    last = _seed_component(_close(pair >= 0.26 * pair.max(), dilate=True), seed, pair)
    if last is not None:
        pair = _normalize_or(pair * (0.25 + 0.75 * _normalize(_blur(last, 0.9))), fallback)
    return pair, guide


def _mask(values, guide, threshold):
    binary = values >= threshold
    count, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    if count <= 2:
        return binary
    guide = _normalize_or(guide, values)
    seed_map = _normalize_or(values * (0.25 + 0.75 * guide), values)
    seed = np.unravel_index(seed_map.argmax(), seed_map.shape)
    best_score, selected = -np.inf, binary
    for label in range(1, count):
        component = labels == label
        support = guide[component]
        score = (4.5 * seed_map[component].sum() + 2.8 * support.sum() + 2 * support.max()
                 + 0.20 * values[component].sum() - 0.15 * component.mean())
        score += float(component[seed])
        if score > best_score:
            best_score, selected = score, component
    return _close(selected).astype(bool)


def _best_pair(audio, frame):
    if not audio.slots or not frame.slots:
        raise ValueError("Both modalities must provide object slots")

    def field(scene, name):
        return torch.stack([getattr(slot, name).float() for slot in scene.slots])

    audio_emb = F.normalize(field(audio, "semantic_embedding"), dim=1)
    image_emb = F.normalize(field(frame, "semantic_embedding"), dim=1)
    spatial = sum(
        weight * (field(audio, name).softmax(1) @ field(frame, name).softmax(1).T)
        for name, weight in (("azimuth", 2), ("elevation", 1), ("distance", 1))
    ) / 4
    ac = torch.tensor([slot.confidence for slot in audio.slots])
    vc = torch.tensor([slot.confidence for slot in frame.slots])
    scores = torch.nan_to_num((audio_emb @ image_emb.T) * spatial * ac[:, None] * vc[None, :])
    # The historical scorer resolves ties in visual-slot order.
    visual, audio = divmod(int(scores.T.argmax()), len(ac))
    return audio, visual


def sounding_region(audio, frame, global_attention, *, size, threshold):
    if not 0 < threshold <= 1:
        raise ValueError("The mask threshold must be in (0, 1]")
    a, v = _best_pair(audio, frame)
    visual = frame.slots[v].spatial
    visual_guide = _gaussian(_axes(AZIMUTH[visual.azimuth], ELEVATION[visual.elevation]), 0.13)
    guide = _av_guide(visual_guide, _audio_guide(audio.slots[a]))
    attention = torch.nan_to_num(global_attention.float(), nan=0.0, posinf=0.0, neginf=0.0)
    heatmap, guide = _guided_heatmap(attention.reshape(16, 16).numpy(), guide)
    heatmap = _normalize(cv2.resize(heatmap, size, interpolation=cv2.INTER_LINEAR))
    guide = cv2.resize(guide, size, interpolation=cv2.INTER_LINEAR)
    return AVLocalization(torch.from_numpy(heatmap), torch.from_numpy(_mask(heatmap, guide, threshold)), a, v)
