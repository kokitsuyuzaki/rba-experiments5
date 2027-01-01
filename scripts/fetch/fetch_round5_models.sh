#!/usr/bin/env bash
# Models and data for the round 5 expansion to ten audited papers.
#
# Ordered cheapest first, so that a stream that has to be killed has already
# delivered something.  Each asset lands in its own directory under
# $RBA5_DATA_ROOT/raw, and nothing is extracted into a directory that also
# holds scripts: these are downloads, and downloads are untrusted input.
#
# Sizes, checked against the hosts before writing this:
#   TU-Fold      103 MB   GitHub release v0.0.1
#   RNAret       983 MB   Zenodo 18313475 (dataset.tar.gz is already on disk)
#   KnotFold       -      GitHub clone, weights via its own script
#   structRFM   5954 MB   Zenodo 16754363, checkpoints + task data
set -u
DATA=${RBA5_DATA_ROOT:-/data/rba5}
mkdir -p "$DATA/raw"

get () {  # url, destination directory, filename
    local url=$1 dir=$2 name=$3
    mkdir -p "$dir"
    if [ -s "$dir/$name" ]; then
        echo "=== $(date -Is) $name already here"
        return 0
    fi
    echo "=== $(date -Is) fetching $name"
    curl -sL --fail --retry 3 --retry-delay 30 -C - -o "$dir/$name" "$url" \
        && echo "=== $(date -Is) $name done ($(stat -c%s "$dir/$name") bytes)" \
        || echo "=== $(date -Is) $name FAILED"
}

untar () {  # archive, destination
    local arc=$1 dest=$2
    [ -s "$arc" ] || return 0
    mkdir -p "$dest"
    echo "=== $(date -Is) extracting $(basename "$arc")"
    tar xzf "$arc" -C "$dest" && echo "=== $(date -Is) extracted"
}

# --- TU-Fold (RNA8F, three splits) -----------------------------------------
base=https://github.com/ygjiyn/tu_fold/releases/download/v0.0.1
get "$base/datasets.tar.gz"      "$DATA/raw/tufold" datasets.tar.gz
get "$base/model_weights.tar.gz" "$DATA/raw/tufold" model_weights.tar.gz
untar "$DATA/raw/tufold/datasets.tar.gz"      "$DATA/raw/tufold/extract"
untar "$DATA/raw/tufold/model_weights.tar.gz" "$DATA/raw/tufold/extract"

# --- RNAret weights (the dataset is already on disk) -----------------------
get "https://zenodo.org/records/18313475/files/model.tar.gz?download=1" \
    "$DATA/raw/rnaret" model.tar.gz
untar "$DATA/raw/rnaret/model.tar.gz" "$DATA/raw/rnaret/extract_model"

# --- KnotFold --------------------------------------------------------------
if [ ! -d "$DATA/vendor/KnotFold" ]; then
    echo "=== $(date -Is) cloning KnotFold"
    git clone --quiet --depth 20 https://github.com/gongtiansu/KnotFold.git \
        "$DATA/vendor/KnotFold" && echo "=== $(date -Is) KnotFold cloned"
fi

# --- structRFM -------------------------------------------------------------
get "https://zenodo.org/records/16754363/files/checkpoints.tar.gz?download=1" \
    "$DATA/raw/structrfm" checkpoints.tar.gz
get "https://zenodo.org/records/16754363/files/tasks_data.tar.gz?download=1" \
    "$DATA/raw/structrfm" tasks_data.tar.gz
untar "$DATA/raw/structrfm/checkpoints.tar.gz" "$DATA/raw/structrfm/extract"
untar "$DATA/raw/structrfm/tasks_data.tar.gz"  "$DATA/raw/structrfm/extract"

echo "=== $(date -Is) round 5 model fetch finished"
du -sh "$DATA"/raw/tufold "$DATA"/raw/rnaret "$DATA"/raw/structrfm 2>/dev/null
