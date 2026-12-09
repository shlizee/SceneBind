#!/usr/bin/env bash
# Data preparation code for SceneBind - part of "SceneBind: Binding What and Where Across Vision, Audio, and Language".
# Copyright (c) 2025-2027 University of Washington. Developed in UW NeuroAI Lab by Mingfei Chen.
# SPDX-License-Identifier: BSD-3-Clause

# Download and process the released Binaural and Sphere360 splits.
set -eu
if [[ $# != 2 || ( $1 != smoke && $1 != full ) ]]; then
    echo "Usage: bash reproduce_splits.sh {smoke|full} OUTPUT_DIR" >&2
    exit 2
fi
mode=$1
output=$2/$mode
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
failed=0

# Fixed release IDs keep the smoke run small and select the same window at both steps.
for sample in binaural:train:023552 binaural:val:000332 binaural:test:000084 \
              sphere360:train:003907 sphere360:val:000361 sphere360:test:000093; do
    IFS=: read -r dataset split ordinal <<< "$sample"
    selection=()
    if [[ $mode == smoke ]]; then
        selection=(--sample-id "$sample")
    fi
    args=("$dataset" "$split" --output "$output" "${selection[@]}")
    echo "$dataset $split ($mode)"
    python "$script_dir/reproduce.py" download "${args[@]}" || failed=1
    # Partial downloads still produce a map of usable originals.
    python "$script_dir/reproduce.py" prepare "${args[@]}" \
        --sources "$output/${dataset}_${split}_download.json" || failed=1
done
exit "$failed"
