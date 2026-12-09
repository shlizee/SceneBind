# Changes to the SpaSet subset

- `models/query_decoder.py` exposes the CLS query's visual cross-attention.
  `models/joint_avt.py` forwards the optional attention output for localization.
  Both files retain the inherited BSD-2-Clause license.
- `datasets/av_dataset.py` accepts an external exclusion-list directory through
  `SCENEBIND_BINAURAL_FILTER_DIR`. The original research list files remain data
  inputs outside the source package.
- `models/audio_detr.py` uses the release's paper-derived STFT/CNN frontend in
  `models/binaural_frontend.py`. It preserves the historical CNN parameter
  names and discards the unused pooled linear/GRU branch on legacy model loads.
  This compatibility path supports weights-only initialization. Historical
  optimizer-state resume requires the original training engine.
