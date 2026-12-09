# Third-party model dependencies

| Dependency | Role | How SceneBind obtains it |
| --- | --- | --- |
| [M2D-CLAP](m2d/README.md) | Frozen audio encoder and its base checkpoint | Authorized users fetch the exact NTT checkout and checkpoint directly from upstream. |
| [SigLIP2](siglip2/README.md) | Frozen image and text encoder | The setup script fetches the pinned Apache-2.0 OpenCLIP conversion and tokenizer from the upstream Hub repo. |
| OpenCLIP and timm | Model and tokenizer implementations | Versioned Python packages installed with `pip install -e '.[models]'`. |

Use `python third_party/fetch.py --siglip2 --output-dir local` to prepare
SigLIP2. Add `--m2d` if you are authorized to use M2D under NTT's terms.
See the [SceneBind dependency provenance](https://github.com/shlizee/SceneBind/blob/main/docs/DEPENDENCIES.md)
for the engine, spatial audio lineage, and other runtime dependencies.
