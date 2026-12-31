# The pipeline from raw data to the two manuscripts.
#
# Not everything here is cheap.  The cmscan annotations take an hour each and
# the retraining takes hours on a GPU shared with another project, so those
# rules are written to be run deliberately rather than swept up by a bare
# `snakemake`.  The default target is everything the manuscripts need that
# does not require a GPU.
#
#   snakemake -c8 manuscripts        # tables, figures, both PDFs
#   snakemake -c30 rfam              # the cmscan annotations (slow)
#   snakemake -c1 ablation           # Phase 8 retraining (needs the GPU)
#
# Large data lives under $RBA5_DATA_ROOT and is never written into the repo.

import os

DATA = os.environ.get("RBA5_DATA_ROOT", "/data/rba5")
PY = "/data/conda/envs/rba5-py/bin/python"
QUARTO = "/data/conda/envs/rba4-doc/bin/quarto"

TESTSETS = ["TS0", "bpRNAnew", "TestSetA", "TestSetB", "archiveII"]
TABLES = expand("manuscript/_table{n}.md", n=[1, 2, 3, 4])
FIGURES = [
    "results/figures/figure1_concept.pdf",
    "results/figures/figure2_exposure.pdf",
    "results/figures/figure3_claim_audit.pdf",
    "results/figures/figure4_similarity.pdf",
    "results/figures/figure6_pair_decomposition.pdf",
    "results/figures/figure7_augmentation.pdf",
]


rule all:
    input: "manuscript/paper.pdf", "manuscript/paper_ja.pdf"


rule manuscripts:
    input: "manuscript/paper.pdf", "manuscript/paper_ja.pdf"


rule rfam:
    input: expand("results/tables/rfam/rfam_{ds}.tsv", ds=TESTSETS + ["TR0"])


rule ablation:
    input: "results/figures/figure5_removal.pdf"


# ---------------------------------------------------------------- annotation

rule assign_rfam:
    output: "results/tables/rfam/rfam_{ds}.tsv"
    threads: 30
    shell:
        "{PY} scripts/annotation/assign_rfam.py --dataset {wildcards.ds} "
        "--out {output} --threads {threads} "
        "--keep-tblout " + DATA + "/cache/cmscan/{wildcards.ds}.tblout"


rule clusters:
    input: "results/tables/rfam/rfam_{ds}.tsv"
    output: "results/tables/clusters_{ds}_rfam.tsv"
    shell: "{PY} scripts/annotation/make_clusters.py --rfam {input} --out {output}"


# ------------------------------------------------------------------- the audit

rule claim_audit_A01:
    input:
        pred=expand("results/predictions/{p}.tsv.gz",
                    p=["TS0_from_TR0", "bpRNAnew_from_TR0",
                       "TestSetA_from_TrainSetA", "TestSetB_from_TrainSetA"]),
        clusters=expand("results/tables/clusters_{ds}_rfam.tsv",
                        ds=["TS0", "bpRNAnew", "TestSetA", "TestSetB"]),
    output:
        "results/tables/claim_audit_A01_MXfold2.tsv",
        "results/tables/audited_tables_A01_MXfold2.tsv",
    shell:
        "{PY} scripts/audit/claim_audit.py --audit A01_MXfold2 "
        "--predictions {input.pred} "
        "--rerun MXfold2=TS0:" + DATA + "/rerun/mxfold2_TR0/TS0.result "
        "MXfold2=bpRNAnew:" + DATA + "/rerun/mxfold2_TR0/bpRNAnew.result "
        "MXfold2=TestSetA:" + DATA + "/rerun/mxfold2_TrainSetA/TestSetA.result "
        "MXfold2=TestSetB:" + DATA + "/rerun/mxfold2_TrainSetA/TestSetB.result "
        "--clusters TS0=results/tables/clusters_TS0_rfam.tsv "
        "bpRNAnew=results/tables/clusters_bpRNAnew_rfam.tsv "
        "TestSetA=results/tables/clusters_TestSetA_rfam.tsv "
        "TestSetB=results/tables/clusters_TestSetB_rfam.tsv"


rule claim_audit_A02:
    input:
        pred=["results/predictions/archiveII393_from_RNAStrAlign.tsv.gz",
              "results/predictions/TS0_from_TR0.tsv.gz"],
        clusters=["results/tables/clusters_TS0_rfam.tsv",
                  "results/tables/clusters_archiveII393_family.tsv"],
    output:
        "results/tables/claim_audit_A02_UFold.tsv",
        "results/tables/audited_tables_A02_UFold.tsv",
    shell:
        "{PY} scripts/audit/claim_audit.py --audit A02_UFold "
        "--predictions {input.pred} "
        "--rerun UFold=archiveII393:" + DATA + "/rerun/ufold/archiveII393.result "
        "UFold=TS0:" + DATA + "/rerun/ufold/TS0.result "
        "--clusters TS0=results/tables/clusters_TS0_rfam.tsv "
        "archiveII393=results/tables/clusters_archiveII393_family.tsv"


rule exposure_strata:
    output: "results/tables/archiveII_exposure_strata.tsv"
    shell: "{PY} scripts/audit/archiveII_exposure_strata.py --out {output}"


rule augmentation_audit:
    output:
        "results/tables/ufold_augmentation_parents.tsv",
        "results/tables/ufold_augmentation_summary.tsv",
    shell: "{PY} scripts/audit/ufold_augmentation_audit.py"


# ------------------------------------------------------------ Phase 8 (GPU)

rule training_variants:
    input:
        train_rfam="results/tables/rfam/rfam_TR0.tsv",
        test_rfam="results/tables/rfam/rfam_TS0.tsv",
        neighbours="results/tables/neighbours/TR0_vs_TS0.tsv.gz",
    output: DATA + "/ablation/TR0_TS0/variants.tsv"
    shell:
        "{PY} scripts/ablation/build_training_variants.py --train TR0 --test TS0 "
        "--neighbours {input.neighbours} --train-rfam {input.train_rfam} "
        "--test-rfam {input.test_rfam} --outdir " + DATA + "/ablation/TR0_TS0 "
        "--seeds 1 2 3 --min-remaining 500"


rule retrain:
    # One job at a time: the GPU is shared.  See docs/blockers.md BL-09.
    input: DATA + "/ablation/TR0_TS0/variants.tsv"
    output: DATA + "/ablation/runs/ablation_results.tsv"
    shell:
        "{PY} scripts/ablation/train_mxfold2_variants.py "
        "--variants " + DATA + "/ablation/TR0_TS0 --test TS0 "
        "--test-list " + DATA + "/extract/bpRNA/data/TS0-canonicals.lst "
        "--outdir " + DATA + "/ablation/runs --epochs 3 --jobs 1 --seeds 1"


# ------------------------------------------------------------------- figures

rule figure5:
    input: DATA + "/ablation/runs/ablation_results.tsv"
    output: "results/figures/figure5_removal.pdf"
    shell: "{PY} scripts/figures/figure5_removal.py --results {input} --out {output}"


rule figure3:
    input:
        "results/tables/audited_tables_A01_MXfold2.tsv",
        "results/tables/audited_tables_A02_UFold.tsv",
    output: "results/figures/figure3_claim_audit.pdf"
    shell: "{PY} scripts/figures/figure3_claim_audit.py --out {output}"


rule figure7:
    input: "results/tables/ufold_augmentation_child_identity.tsv"
    output: "results/figures/figure7_augmentation.pdf"
    shell: "{PY} scripts/figures/figure7_augmentation.py --out {output}"


rule tables:
    input:
        "results/tables/claim_audit_A01_MXfold2.tsv",
        "results/tables/claim_audit_A02_UFold.tsv",
        "results/tables/archiveII_exposure_strata.tsv",
        "results/tables/benchmark_exposure.tsv",
    output: TABLES
    shell: "{PY} scripts/figures/make_manuscript_tables.py"


rule versions:
    output: "config/versions.yaml"
    shell: "{PY} scripts/record_versions.py"


# ----------------------------------------------------------------- manuscript

rule render:
    input:
        qmd="manuscript/{paper}.qmd",
        tables=TABLES,
        figures=FIGURES,
        bib="manuscript/references.bib",
    output: "manuscript/{paper}.pdf"
    wildcard_constraints: paper="paper|paper_ja|supplementary"
    shell:
        "cd manuscript && PATH=$HOME/.TinyTeX/bin/x86_64-linux:$PATH "
        "{QUARTO} render {wildcards.paper}.qmd --to pdf"


rule test:
    shell: "cd {workflow.basedir} && {PY} -m pytest tests/ -q"
