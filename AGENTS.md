# SceneBind release repository

Treat this directory as the public release tree. Import only files needed to install, run, reproduce, or understand the documented release. Review imports file by file. Avoid copying entire research workspaces or experiment directories.

## Repository layout

| Path | Contents |
| --- | --- |
| `README.md` | Project overview, installation, quick start, and links to the paper, data setup, checkpoints, demo, citation, acknowledgment, and license information as available |
| `LICENSE` | BSD Modified License for original SceneBind code and the project copyright notice |
| `scenebind/` | First-party SceneBind package, including adapters that call third-party components |
| `configs/` | Configurations referenced by supported release commands |
| `third_party/<project>/` | Redistributable upstream code, its original license and notices, and provenance and modification records |
| `data/` | Dataset setup documentation, download scripts, preprocessing pipelines, and redistribution-cleared manifests or fixtures |
| `demo/` | Demo entry points, setup instructions, and assets cleared for public display and distribution |

Create directories when they have release content. Keep caches, environments, datasets, weights, training runs, and generated outputs outside the tracked tree. Give user-facing commands configurable input and output paths. Use repo-relative examples and remove lab-specific paths, credentials, private URLs, and machine-specific assumptions. Write first-party documentation, docstrings, and code comments in English. Preserve upstream license text and notices verbatim.

## Code licenses and upstream changes

- Preserve the root BSD Modified License. Use the project notice in first-party source headers with `SPDX-License-Identifier: BSD-3-Clause`. Credit the University of Washington and the UW NeuroAI Lab as stated in `LICENSE`. Preserve inherited attribution and state the scope of the code license in the README.
- Use a normal versioned dependency for upstream code that can be installed separately. Put any vendored source or copied snippets in `third_party/<project>/`. Before import, verify the license at the exact upstream revision and fulfill its redistribution requirements. If redistribution terms are missing or unclear, leave the source out and document the upstream installation route if available.
- Keep the original `LICENSE` or `COPYING`, relevant `NOTICE` files, and required headers with each vendored component. In its `README.md`, record the upstream project, canonical URL, exact commit or release, imported paths, and applicable license. Carry required notices into any release artifacts that contain the component.
- For modified upstream code, retain the upstream notices and mark edited files with a prominent change notice where the license requires it. Add a `CHANGES.md` beside the component license listing the affected files, what changed, and why. Record the upstream revision there or reference the component README. Keep modifications confined to the upstream component and its first-party adapter.

## Data and demo assets

- Redistribute original third-party data only when the exact asset has a verified Creative Commons license or CC0 designation that permits the intended distribution. Record the asset, original source, creator or rightsholder, license and version, and any required attribution or changes in `data/README.md` or an asset manifest linked from it. Verify restrictions on adaptations, commercial use, and share-alike against the intended release.
- Keep non-CC or unverified raw data out of Git, release archives, public storage, Hugging Face, and hosted demos. This includes samples and excerpts in audio, video, frames, and thumbnails. Cropping, transcoding, or embedding in a demo does not clear redistribution rights. Check derived artifacts such as annotations, features, and manifests against upstream terms before distributing them, and omit any that contain restricted source content or private metadata.
- For restricted datasets, link to the official source and its license or access terms. Document required registration or approval, a supported download path, and expected preprocessing inputs and outputs. Download scripts must use the provider's permitted access route and accept user-supplied credentials or locally obtained files as needed. Use synthetic fixtures when a workflow needs an example without upstream data.
- Give `demo/` a README with the run command, checkpoint requirements, and asset credits. Apply the data policy to everything the demo serves, including generated payloads and remotely hosted media.

## Hugging Face checkpoints

- Host release checkpoints in a Hugging Face model repository. Keep weight binaries out of Git. Document the model repository ID, pinned revision, filenames, compatible configuration, and tested download and load commands.
- Verify permission to distribute each checkpoint under the applicable base-model, teacher-model, and data terms before uploading. Use the checkpoint's own verified license in the model card. Document the model's origin, training data references, intended use, limitations, and compatible SceneBind release. Keep local checkpoints, optimizer states, and training logs out of release artifacts.

## Acknowledgments and citation

Follow the [SAVVY README](https://github.com/shlizee/savvy#readme) for its quick links, citation, and component-specific license references. In the SceneBind README, add an **Acknowledgments** section crediting the upstream projects, models, datasets, and contributors used by the release. Identify each one's role and link to its canonical source or paper. Link to applicable license files or upstream terms in the **License** section, and provide the verified SceneBind paper citation when available.

## Before release

Review the staged files and the exact refs and artifacts being published, including any Git LFS objects, archives, and demo assets. Search for raw or restricted data, secrets, private paths, internal URLs, and generated outputs. Verify the license, attribution, and modification records for every redistributed component or asset. From a fresh checkout, run the documented setup and smoke-test each published entry point with cleared inputs. Record any verification that remains outstanding before publishing.

## SceneBind code lineage

SpaSet is an earlier first-party SceneBind implementation. Its imported
historical engine lives in `scenebind/_engine/` and retains its original
attribution and BSD-2-Clause license. Use the third-party rules above for
external dependencies and for any external code found within a research draft.
