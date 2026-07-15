"""Unified dataset loading for HF hub datasets, GUE, GBM, and local files.

Everything downstream (tokenization, training) consumes a `datasets.DatasetDict`
with columns [text_column, label_column] and int labels, regardless of source.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

from src.config_schema import DatasetConfig

GT_BENCHMARKS_ROOT = Path("/data/gt_benchmarks")


def load_task_dataset(cfg: DatasetConfig) -> DatasetDict:
    """Dispatch to the right loader based on `cfg.source`."""
    if cfg.source == "hf":
        return _load_hf(cfg)
    if cfg.source == "local":
        return _load_local(cfg)
    if cfg.source == "gue":
        return _load_gue(cfg)
    if cfg.source == "gbm":
        return _load_gbm(cfg)
    raise ValueError(f"Unknown dataset source: {cfg.source}")


def _standardize(ds: DatasetDict, cfg: DatasetConfig) -> DatasetDict:
    """Rename to canonical columns, drop everything else, cast labels to int."""
    out = {}
    for split_name, split in ds.items():
        cols_to_drop = [c for c in split.column_names if c not in (cfg.text_column, cfg.label_column)]
        split = split.remove_columns(cols_to_drop)
        if cfg.text_column != "sequence":
            split = split.rename_column(cfg.text_column, "sequence")
        if cfg.label_column != "label":
            split = split.rename_column(cfg.label_column, "label")
        out[split_name] = split
    return _encode_string_labels(DatasetDict(out))


def _encode_string_labels(ds: DatasetDict) -> DatasetDict:
    """Map string class labels to int ids using one vocabulary shared across
    all splits (sorted for determinism), so the same string always maps to
    the same id in train/validation/test. No-op if labels are already int."""
    any_split = next(iter(ds.values()))
    if "label" not in any_split.features or any_split.features["label"].dtype != "string":
        return ds
    label_to_id = {label: i for i, label in enumerate(sorted({l for split in ds.values() for l in split["label"]}))}
    return DatasetDict({
        name: split.map(lambda ex: {"label": label_to_id[ex["label"]]})
        for name, split in ds.items()
    })


def _load_hf(cfg: DatasetConfig) -> DatasetDict:
    ds = load_dataset(cfg.path, cache_dir=str(GT_BENCHMARKS_ROOT / "hf_cache"))
    ds = _remap_splits(ds, cfg)
    return _standardize(ds, cfg)


def _remap_splits(ds: DatasetDict, cfg: DatasetConfig) -> DatasetDict:
    """Ensure canonical 'train'/'validation'/'test' keys exist; carve a
    validation split out of train if the source dataset doesn't have one."""
    remap = {}
    if cfg.train_split in ds:
        remap["train"] = ds[cfg.train_split]
    if cfg.val_split in ds:
        remap["validation"] = ds[cfg.val_split]
    if cfg.test_split in ds:
        remap["test"] = ds[cfg.test_split]
    result = DatasetDict(remap)
    if "validation" not in result and "train" in result:
        split = result["train"].train_test_split(test_size=0.1, seed=42)
        result["train"] = split["train"]
        result["validation"] = split["test"]
    return result


def _load_local(cfg: DatasetConfig) -> DatasetDict:
    """Local CSV/TSV/Parquet files, one per split, at
    {path}/{split}.{csv,tsv,parquet}. Used for 16S and pre-downloaded resLens data."""
    base = Path(cfg.path)
    splits = {}
    for split_key, split_name in (("train", cfg.train_split), ("validation", cfg.val_split), ("test", cfg.test_split)):
        for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv), (".tsv", lambda p: pd.read_csv(p, sep="\t"))):
            fp = base / f"{split_name}{ext}"
            if fp.exists():
                splits[split_key] = Dataset.from_pandas(reader(fp), preserve_index=False)
                break
    if not splits:
        raise FileNotFoundError(f"No split files found under {base} for {cfg.name}")
    return _standardize(DatasetDict(splits), cfg)


def _load_gue(cfg: DatasetConfig) -> DatasetDict:
    """GUE tasks: one subdir per subtask under {path}/{subtask}/{split}.csv.
    The leannmlindsey/GUE snapshot ships these WITH a header row
    ("sequence,label"), so we read it normally rather than with
    header=None (which would ingest the header as a bogus data row)."""
    assert cfg.subtask, "GUE datasets require `subtask` to be set in the dataset config"
    base = Path(cfg.path) / cfg.subtask
    splits = {}
    for split_key, split_name in (("train", "train"), ("validation", "dev"), ("test", "test")):
        fp = base / f"{split_name}.csv"
        if fp.exists():
            df = pd.read_csv(fp)
            df = df.rename(columns={df.columns[0]: "sequence", df.columns[1]: "label"})
            splits[split_key] = Dataset.from_pandas(df, preserve_index=False)
    return DatasetDict(splits)


def _load_gbm(cfg: DatasetConfig) -> DatasetDict:
    """Genomic Benchmarks tasks, e.g. katarinagresova/demo_coding_vs_intergenomic_seqs."""
    ds = load_dataset(cfg.path, cache_dir=str(GT_BENCHMARKS_ROOT / "hf_cache"))
    ds = _remap_splits(ds, cfg)
    return _standardize(ds, cfg)
