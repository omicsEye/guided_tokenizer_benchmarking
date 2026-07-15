"""Task registries for GUE and Genomic Benchmarks (GBM) suites.

These are lists of (subtask name -> num_classes/metadata) so sweep configs
can be generated programmatically rather than hand-written per subtask.
"""
from __future__ import annotations

# GUE subtasks — directory names and num_classes verified directly against
# the downloaded leannmlindsey/GUE snapshot (2026-07-02), NOT guessed from
# the DNABERT-2 paper naming, which differs (e.g. "tf_0" -> "human_tf_0",
# "H3" -> "emp_H3", "covid" -> "virus_covid"). EPI_* tasks are deliberately
# excluded: they're sequence-PAIR classification (columns
# enhancer,promoter,label, ~6-7.5k "classes" which are actually just
# per-pair ids), which the current single-sequence loader can't handle —
# flagged as a known gap, not silently dropped.
GUE_TASKS = {
    "prom_core_all": 2,
    "prom_core_notata": 2,
    "prom_core_tata": 2,
    "prom_300_all": 2,
    "prom_300_notata": 2,
    "prom_300_tata": 2,
    "splice_reconstructed": 3,
    "human_tf_0": 2, "human_tf_1": 2, "human_tf_2": 2, "human_tf_3": 2, "human_tf_4": 2,
    "mouse_0": 2, "mouse_1": 2, "mouse_2": 2, "mouse_3": 2, "mouse_4": 2,
    "emp_H3": 2, "emp_H3K4me1": 2, "emp_H3K4me2": 2, "emp_H3K4me3": 2,
    "emp_H3K9ac": 2, "emp_H3K14ac": 2, "emp_H3K36me3": 2, "emp_H3K79me3": 2,
    "emp_H4": 2, "emp_H4ac": 2,
    "virus_covid": 9,
    "fungi_species_20": 20,
    "virus_species_40": 25,  # dir name says 40, actual label count in train.csv is 25
    "phage_fragments": 2,
}

# GUE tasks present in the snapshot but NOT in GUE_TASKS (sequence-pair
# schema, unsupported by the current loader) — see comment above.
GUE_UNSUPPORTED_TASKS = [
    "EPI_GM12878", "EPI_HUVEC", "EPI_HeLa-S3", "EPI_IMR90", "EPI_K562", "EPI_NHEK",
]

# Genomic Benchmarks tasks (name -> HF hub id, num_classes). Repo ids
# verified on the Hub (2026-07-02) — they carry a "Genomic_Benchmarks_"
# prefix not present in the paper's short names.
GBM_TASKS = {
    "demo_coding_vs_intergenomic_seqs": ("katarinagresova/Genomic_Benchmarks_demo_coding_vs_intergenomic_seqs", 2),
    "human_nontata_promoters": ("katarinagresova/Genomic_Benchmarks_human_nontata_promoters", 2),
    "human_enhancers_ensembl": ("katarinagresova/Genomic_Benchmarks_human_enhancers_ensembl", 2),
    "human_enhancers_cohn": ("katarinagresova/Genomic_Benchmarks_human_enhancers_cohn", 2),
    "human_ocr_ensembl": ("katarinagresova/Genomic_Benchmarks_human_ocr_ensembl", 2),
    "demo_human_or_worm": ("katarinagresova/Genomic_Benchmarks_demo_human_or_worm", 2),
}


def gue_dataset_config_dict(subtask: str, num_classes: int, gue_root: str) -> dict:
    return {
        "name": f"gue_{subtask}",
        "source": "gue",
        "path": gue_root,
        "subtask": subtask,
        "num_classes": num_classes,
        "text_column": "sequence",
        "label_column": "label",
    }


def gbm_dataset_config_dict(name: str, hf_id: str, num_classes: int) -> dict:
    return {
        "name": f"gbm_{name}",
        "source": "gbm",
        "path": hf_id,
        "num_classes": num_classes,
        "text_column": "seq",
        "label_column": "label",
    }
