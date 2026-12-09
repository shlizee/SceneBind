# Python implementation for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

"""Paper-model inference from explicitly supplied, local checkpoints."""

import json
from functools import cached_property
from pathlib import Path
from threading import Lock

import torch
from torch.nn import functional as F

from .checkpoints import restore_release_state
from .types import Scene, Slot

SIGLIP_MODEL = "ViT-SO400M-16-SigLIP2-256"
_VISUAL_FORWARD_LOCK = Lock()


def _file(path, role: str) -> Path:
    path = Path(path).expanduser().absolute()
    if not path.is_file():
        raise FileNotFoundError(f"{role} file does not exist: {path}")
    return path


class CheckpointEncoder:
    def __init__(
        self, checkpoint, *, m2d_source, m2d_weights, siglip_snapshot=None,
        device="cpu", config=None, trusted_checkpoint: bool = False,
    ):
        from ._engine.models.audio_detr import SpatialAudioDETR
        from ._engine.models.joint_avt import JointAVTModel
        from ._engine.models.visual_detr import SpatialVisualDETR

        checkpoint = Path(checkpoint).expanduser()
        if checkpoint.is_dir():
            checkpoint = checkpoint / "latest.pt"
        checkpoint = _file(checkpoint, "SceneBind checkpoint")
        cfg_path = _file(config or checkpoint.with_name("config.json"), "Model config")
        settings = json.loads(cfg_path.read_text(encoding="utf-8"))
        slots = int(settings["n_slots"])
        if slots not in (10, 50):
            raise ValueError("The paper runtime supports the 10-slot and 50-slot models")
        if settings.get("audio_tokenizer", "m2d") != "m2d" or settings.get("use_text_adapter"):
            raise ValueError("Use an M2D paper checkpoint with frozen, external SigLIP2 text")
        self.device = torch.device(device)
        self.siglip_snapshot = Path(siglip_snapshot).expanduser() if siglip_snapshot else None

        module = _file(Path(m2d_source) / "examples" / "portable_m2d.py", "Upstream M2D module")
        m2d_weights = _file(m2d_weights, "M2D weights")
        architecture = {
            "n_slots": slots,
            "n_sem_decoder_layers": int(settings.get("n_sem_layers", 1)),
            "n_spa_decoder_layers": int(settings.get("n_spa_layers", 1)),
        }
        audio = SpatialAudioDETR(
            **architecture, freeze_m2d=True, freeze_alignment=True,
            m2d_module_path=str(module.parent), m2d_ckpt=str(m2d_weights),
            audio_proj_num_blocks=int(settings.get("audio_proj_num_blocks", 5)),
        )
        self.model = JointAVTModel(audio, SpatialVisualDETR(**architecture), None)
        payload = torch.load(
            checkpoint, map_location="cpu", weights_only=not trusted_checkpoint, mmap=True
        )
        restore_release_state(self.model, payload.get("model_state_dict", payload), settings, m2d_weights)
        self.model.to(self.device).eval().requires_grad_(False)

    @cached_property
    def siglip(self):
        if self.siglip_snapshot is None:
            raise ValueError("Specify siglip_snapshot for image and text encoding")
        import open_clip
        from open_clip.tokenizer import HFTokenizer

        weights = _file(self.siglip_snapshot / "open_clip_model.safetensors", "SigLIP2 weights")
        _file(self.siglip_snapshot / "tokenizer.json", "SigLIP2 tokenizer")
        # A local weight path bypasses OpenCLIP's WebLI preprocessing preset.
        webli = open_clip.get_pretrained_cfg(SIGLIP_MODEL, "webli")
        model, _, preprocess = open_clip.create_model_and_transforms(
            SIGLIP_MODEL, pretrained=str(weights),
            image_mean=webli["mean"], image_std=webli["std"],
            image_interpolation=webli["interpolation"], image_resize_mode=webli["resize_mode"],
        )
        model = model.to(self.device).eval().requires_grad_(False)
        text_config = open_clip.get_model_config(SIGLIP_MODEL)["text_cfg"]
        tokenizer = HFTokenizer(
            str(self.siglip_snapshot), context_length=model.context_length,
            **text_config["tokenizer_kwargs"],
        )
        return model, preprocess, tokenizer

    @torch.inference_mode()
    def encode_audio(self, value, *, start_sec: float = 0, sample_rate: int | None = None):
        from .media import binaural_window

        wave = binaural_window(value, start_sec=start_sec, sample_rate=sample_rate)
        return self._encode_audio_wave(wave)

    def _encode_audio_wave(self, wave):
        sem, spa = self.model.forward_audio(wave.unsqueeze(0).to(self.device), source_sr=32000)
        return _scene("audio", sem, spa)

    @torch.inference_mode()
    def encode_ego_av_audio(self, path):
        """Encode the whole aligned clip for the paper's Ego-AV-Loc protocol."""
        import soundfile as sf
        import torchaudio

        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(samples.T[:2]).contiguous()
        if wave.shape[0] == 1:
            wave = wave.repeat(2, 1)
        if rate != 32000:
            wave = torchaudio.functional.resample(wave, rate, 32000)
        return self._encode_audio_wave(wave)

    @torch.inference_mode()
    def encode_audiocaps(self, value, *, start_sec: float = 0, sample_rate: int | None = None):
        from .media import audiocaps_window

        wave = audiocaps_window(value, start_sec=start_sec, sample_rate=sample_rate)
        sem = self.model.forward_audio_semantic_only(wave.unsqueeze(0).to(self.device), source_sr=16000)
        return _scene("audio", sem, None)

    @torch.inference_mode()
    def encode_image(self, value):
        features, _ = self._image_features(value)
        with _VISUAL_FORWARD_LOCK:
            sem, spa = self.model.forward_visual(features)
        return _scene("image", sem, spa)

    def _image_features(self, value):
        from PIL import Image

        model, transform, _ = self.siglip
        if isinstance(value, Image.Image):
            size = value.size
            image = transform(value.convert("RGB"))
        else:
            with Image.open(value) as source:
                size = source.size
                image = transform(source.convert("RGB"))
        with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                            enabled=self.device.type == "cuda"):
            features = model.visual.trunk.forward_features(image.unsqueeze(0).to(self.device))
        if not isinstance(features, torch.Tensor) or features.shape[1:] != (256, 1152):
            raise ValueError("Expected 256 × 1152 SigLIP2 visual patch tokens")
        return features.float(), size

    @torch.inference_mode()
    def localize_av(self, audio, image, *, start_sec=0, sample_rate=None, threshold=0.4):
        audio_scene = self.encode_audio(audio, start_sec=start_sec, sample_rate=sample_rate)
        return self.localize_encoded_audio(audio_scene, image, threshold=threshold)

    @torch.inference_mode()
    def localize_encoded_audio(self, audio_scene, image, *, threshold=0.4, output_size=None):
        from .localization import sounding_region

        features, size = self._image_features(image)
        with _VISUAL_FORWARD_LOCK:
            sem, spatial = self.model.forward_visual(features, return_attention=True)
        return sounding_region(
            audio_scene, _scene("image", sem, spatial), sem["global_cross_attention"][0].cpu(),
            size=output_size or size, threshold=threshold,
        )

    @torch.inference_mode()
    def encode_text(self, text: str):
        return self.encode_text_batch((text,))[0]

    @torch.inference_mode()
    def encode_text_batch(self, texts):
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Text must be a nonempty string")
        model, _, tokenizer = self.siglip
        scenes = []
        for offset in range(0, len(texts), 64):
            tokens = tokenizer(list(texts[offset:offset + 64])).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                enabled=self.device.type == "cuda"):
                features = model.encode_text(tokens)
            for embedding in F.normalize(features.float(), dim=-1).cpu():
                scenes.append(Scene("text", embedding, (Slot(embedding, 1.0),)))
        return scenes


def _scene(modality, semantic, spatial):
    embeddings = F.normalize(semantic["slot_emb"][0].float(), dim=-1).cpu()
    confidences = semantic["confidence"][0].float().sigmoid().cpu().tolist()
    axes = (
        [spatial[key][0].float().cpu() for key in ("azi_logits", "elev_logits", "dist_logits")]
        if spatial is not None else [[None] * len(embeddings)] * 3
    )
    slots = tuple(Slot(emb, conf, azi, elev, dist) for emb, conf, azi, elev, dist in zip(
        embeddings, confidences, *axes, strict=True,
    ))
    return Scene(modality, F.normalize(semantic["clip_emb"][0].float(), dim=-1).cpu(), slots)
