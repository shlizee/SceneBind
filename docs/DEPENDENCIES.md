# Dependency provenance

| Component | Role and release treatment |
| --- | --- |
| SceneBind / SpaSet | The authors' historical SceneBind draft under its original BSD-2-Clause license. The internal engine retains its license and change record. |
| M2D-CLAP | External semantic encoder and base weights. The verified runtime is upstream commit `3d0c4de9447c404a8d3f9f37e04f53bc902e09b3` with the 2025 M2D-CLAP `checkpoint-30.pth`. The NTT evaluation license restricts redistribution. Supply an authorized upstream checkout and weight file locally. Historical full SceneBind checkpoints include frozen M2D tensors. The Hub export keeps the SceneBind tensors and checks that its separate M2D base is identical to the historical frozen tensors. Confirm the release terms for the SceneBind weight bundle and hosted use of the external M2D base before publication. |
| SELDNet / SpatialCLAP | Architecture and baseline references. The earlier draft's encoder has a SpatialCLAP lineage and that upstream checkout does not include a software license. The release uses a paper-derived STFT/CNN implementation and loads the trained CNN tensors in the SceneBind checkpoint. The unused historical linear/GRU branch is omitted. SpatialCLAP code, pretrained encoder weights, and baseline weights are outside the package. |
| SigLIP2 | Frozen image trunk and text tower. The tested OpenCLIP snapshot is `timm/ViT-SO400M-16-SigLIP2-256` revision `8b4c2efdfd48e0d72644df99ed5dc20c110fc352`, marked Apache-2.0 on the model card. The package uses an external local snapshot. |
| OpenCLIP, timm | Installed as ordinary Python dependencies. OpenCLIP exposes the frozen SigLIP2 model and tokenizer. |
| OpenCV | Installed as an ordinary Python dependency for the sounding-region heatmap, connected components, and mask resizing. |
| FFmpeg | External executable for local media preparation. |

Upstream sources and license texts

- [M2D at the tested revision](https://github.com/nttcslab/m2d/tree/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3) · [NTT evaluation license](https://github.com/nttcslab/m2d/blob/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/LICENSE.pdf)
- [Original SELDNet](https://github.com/sharathadavanne/seld-net) · [SpatialCLAP at the inspected revision](https://github.com/sarulab-speech/SpatialCLAP/tree/4ef788b8a6d198263420c1e6b15623591f443dd4)
- [SigLIP2 snapshot](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-256/tree/8b4c2efdfd48e0d72644df99ed5dc20c110fc352) · [OpenCLIP license](https://github.com/mlfoundations/open_clip/blob/main/LICENSE) · [timm license](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE)
