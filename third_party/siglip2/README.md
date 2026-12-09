# SigLIP2

SceneBind uses the image and text towers from Google's SigLIP2 So400m/16 at
256 pixels. The setup script downloads
[`timm/ViT-SO400M-16-SigLIP2-256` at revision `8b4c2ef`](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-256/tree/8b4c2efdfd48e0d72644df99ed5dc20c110fc352).
The upstream OpenCLIP conversion comes from Google's
[Big Vision checkpoints](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/big_vision/configs/proj/image_text/README_siglip2.md).

| File | Function |
| --- | --- |
| `open_clip_model.safetensors` | Image and text tower weights |
| `open_clip_config.json` | Upstream architecture and preprocessing configuration |
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` | Text tokenizer |

The weight file has SHA-256
`c824f8bb65616a30b57f32e62ca3f4a10287b00f263c989706093cd20daaa4f0`.
See the [upstream model card and citations](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-256/blob/8b4c2efdfd48e0d72644df99ed5dc20c110fc352/README.md)
and the [Apache-2.0 license](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/LICENSE).
Run `python third_party/fetch.py --siglip2 --output-dir local` and set
`SCENEBIND_SIGLIP_SNAPSHOT=local/siglip2` to reuse that snapshot.
