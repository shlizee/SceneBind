# M2D-CLAP

SceneBind uses the frozen M2D-CLAP audio encoder from NTT. The tested source is
[commit 3d0c4de](https://github.com/nttcslab/m2d/tree/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3)
and the companion 2025 `checkpoint-30.pth` from the
[v0.5.0 release](https://github.com/nttcslab/m2d/releases/tag/v0.5.0).
The required checkpoint SHA-256 is
`238521603c04862ab151cdd80980b591cb36ebe844d43203992fac9ef085c8a1`.

The [NTT software evaluation license](https://github.com/nttcslab/m2d/blob/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3/LICENSE.pdf)
limits use to internal noncommercial evaluation and restricts redistribution.
SceneBind loads the upstream source and base checkpoint without modification.
The four SceneBind checkpoint exports omit the frozen M2D tensors.
This directory records provenance and setup. Authorized users can fetch the
pinned files from NTT by running `python third_party/fetch.py --m2d --output-dir local`
from the [SceneBind code checkout](https://github.com/shlizee/SceneBind).
The installer checks the upstream archive checksum and preserves the directory
name required by the M2D loader. SceneBind verifies the extracted base checkpoint
against its export manifest when loading a model.

Credit Daisuke Niizumi and colleagues at NTT for [M2D-CLAP](https://arxiv.org/abs/2503.22104)
and Masked Modeling Duo. Citations and
model details are available in the [upstream README](https://github.com/nttcslab/m2d/tree/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3#readme).
