#!/usr/bin/env bash
# Vendor the authors' own scorer so that tests/test_compat.py can cross-check
# our replica against it.  Not committed: it is the authors' code.
set -euo pipefail
ROOT="${RBA5_DATA_ROOT:-/data/rba5}"
DEST="$ROOT/vendor/mxfold2"
mkdir -p "$DEST" "$ROOT/raw/mxfold2_v011"
cd "$ROOT/raw/mxfold2_v011"
[ -f mxfold2-0.1.1.tar.gz ] || curl -sL -O https://github.com/mxfold/mxfold2/releases/download/v0.1.1/mxfold2-0.1.1.tar.gz
tar xzf mxfold2-0.1.1.tar.gz -C "$ROOT/vendor" mxfold2-0.1.1/mxfold2/compbpseq.py mxfold2-0.1.1/mxfold2/utils/avg-res.py
cp "$ROOT/vendor/mxfold2-0.1.1/mxfold2/compbpseq.py" "$DEST/"
cp "$ROOT/vendor/mxfold2-0.1.1/mxfold2/utils/avg-res.py" "$DEST/"
echo "vendored into $DEST"
