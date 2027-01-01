#!/usr/bin/env bash
# RiNALMo's nine ArchiveII family-wise fine-tuned checkpoints (round 5 §4).
#
# Zenodo 15043668.  Each is 2.6 GB because the checkpoint carries the whole
# 650M-parameter backbone, so this is 23 GB and a couple of hours; it runs as
# its own stream for that reason.  The bpRNA checkpoint is already on disk.
#
# These are what makes RiNALMo a Tier B audit rather than a Tier D one: the
# paper's ArchiveII family-wise claim is evaluated by running the authors'
# own weights, not by reading their table.  Note that RiNALMo also appears in
# Zablocki et al.'s benchmark, but there it is an *embedding* feeding their
# downstream model, which is a different claim by a different paper.
set -u
DATA=${RBA5_DATA_ROOT:-/data/rba5}
dest=$DATA/vendor/rinalmo_weights
mkdir -p "$dest"
base=https://zenodo.org/records/15043668/files

for fam in 5s 16s 23s RNaseP grp1 srp tRNA telomerase tmRNA; do
    f=rinalmo_giga_ss_archiveII-${fam}_ft.pt
    if [ -s "$dest/$f" ]; then
        echo "=== $(date -Is) $f already here"
        continue
    fi
    echo "=== $(date -Is) fetching $f"
    if curl -sL --fail --retry 3 --retry-delay 30 -C - -o "$dest/$f" \
            "$base/$f?download=1"; then
        echo "=== $(date -Is) $f done ($(stat -c%s "$dest/$f") bytes)"
    else
        echo "=== $(date -Is) $f FAILED"
    fi
done
echo "=== $(date -Is) RiNALMo checkpoints finished"
ls -l "$dest"
