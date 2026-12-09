# Open items for paper reproduction

- Finalize the cleared frozen Binaural and Sphere360 manifests. All Binaural
  splits have verified representative-frame indices. The historical extraction
  matched PCM samples and JPEG bytes on one archived example per split. The Sphere360
  final view list and target angles are verified against the reviewed records.
  Pin the exact renderer and environment and validate the recomputed camera
  poses and frame times. The evaluator accepts locally prepared inputs.
- The historical Binaural training annotations and train/val exclusion lists
  match the GPFS copies. The historical validation annotations are still
  needed to verify validation label parity. The downloadable validation split
  uses the mirror and matches the historical cohort. The encoder-cache materialization workflow from public JSONL to
  the historical training layout is pending.
- Verify exact numerical parity with the original encoded inputs.
  The [reference benchmarks](REPRODUCE.md#reference-results) use the
  prepared test media and the documented release environment.
- Confirm Hugging Face destinations, release terms for derived annotations
  and weights, and approved hosted use of the external M2D runtime. The
  staged SceneBind-only checkpoints require the separate M2D base.
- Capture the reproducible environment for the complete paper rerun and
  verify the main training run from prepared public inputs. Historical
  optimizer-state resume is outside the new two-stage interface.
