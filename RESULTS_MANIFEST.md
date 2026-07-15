# Results Manifest

Exact paths and schemas for every result/intermediate/data artifact produced by
this project. Written for a downstream figure/table-building session that has
not seen the experiments run — every path pattern below is verified against
what's actually on disk as of 2026-07-08, not aspirational.

**Ground rule for anything that consumes this manifest:** the task list is
**not fixed**. 8 GUE tasks and `16s_genus` are still landing in
`benchmarking/results/` over the next few days from a sweep in progress (and
a separate Brev instance for 16S). Any script built from this manifest must
**discover** tasks/models/strategies/seeds by globbing the filesystem
(sections 1, 2, 5 give the exact glob patterns), not by importing a hardcoded
list from `benchmark_tasks.py` or `generate_sweep_configs.py`. Those Python
constants are useful as an *ordering/grouping* hint (see the closing section)
but must never gate whether a task's results get included — a task showing up
in `results/` that isn't in those constants yet (e.g. it was added to the
sweep after this manifest was written) must still show up in figures.

---

## 0. Directory roots

| Root | Real path | Notes |
|---|---|---|
| `benchmarking/results/` | symlink → `/data/gt_benchmarks/results/results` | All training results, logs, motifs. Symlink is transparent to every path below — but **plain `find`/`glob` without `-L`/`followlinks` silently returns nothing** under it. Always use `find -L` or Python `Path.glob` on the resolved path, or set `followlinks=True` for `os.walk`. |
| `/data/gt_benchmarks/` | real dir | All dataset raw data, FASTA extraction, k-mer extraction, statistical selection outputs. Per-task subdirs are named by task (see §2). |
| `benchmarking/configs/experiments/generated/` | real dir | Every experiment's input config (source of truth for what *should* exist). |
| `benchmarking/configs/datasets/` | real dir | Per-task `DatasetConfig` YAMLs (§6). |

---

## 1. Training results (`raw_metrics.json` / `results.csv`)

### Path pattern

```
benchmarking/results/<experiment_id>/seed_<seed>/raw_metrics.json
benchmarking/results/<experiment_id>/seed_<seed>/results.csv
benchmarking/results/<experiment_id>/seed_<seed>/resolved_config.yaml
benchmarking/results/<experiment_id>/seed_<seed>/checkpoint/            # best checkpoint (config.json, model.safetensors, tokenizer*.json)
benchmarking/results/<experiment_id>/seed_<seed>/checkpoint-<step>/     # intermediate HF Trainer checkpoints
benchmarking/results/logs/<experiment_id>.log                          # stdout+stderr of the run (launch.sh redirect)
```

`<seed>` is redundant with the trailing `_seed{N}` already inside
`<experiment_id>` — this is intentional (`ExperimentConfig.output_dir =
output_root/experiment_id/seed_{seed}` in `src/config_schema.py:100-101`),
not a bug. Always join as written above, don't try to strip it.

**Auto-discovery command** (do not hardcode task names — this is the whole
inventory of finished runs):

```bash
find -L benchmarking/results -maxdepth 2 -name raw_metrics.json
```

A run is **complete** iff `results.csv` exists in its `seed_<N>/` dir (crashed
runs leave only `resolved_config.yaml` + a log, no `results.csv`/`raw_metrics.json`).

### `experiment_id` → task/model/strategy/seed decomposition

`experiment_id` is built by `scripts/generate_sweep_configs.py`'s
`make_config()` and follows one of 4 fixed prefixes:

| Prefix | Format | Example |
|---|---|---|
| `main` | `main_<model>_<strategy>_<task>_seed<N>` | `main_DNABERT2_117M_gt_guided_gue_fungi_species_20_seed3` |
| `ablation` | `ablation_seqLens_89M_<strategy>_<task>_seed<N>` | `ablation_seqLens_89M_random_tokens_cds_vs_noncds_seed2` |
| `gtvariant` | `gtvariant_seqLens_89M_<strategy>_<task>_seed<N>` | `gtvariant_seqLens_89M_gt_combined_reslens_amr_long_seed0` |
| `satpilot` | `satpilot_seqLens_89M_gt_guided_<task>_N<budget>_seed<N>` | `satpilot_seqLens_89M_gt_guided_cds_vs_noncds_N500_seed0` |

**Do not split on `_` naively** — both `<model>` (e.g. `DNABERT2_117M`,
`seqLens_89M`) and `<task>` (e.g. `gue_fungi_species_20`, `reslens_amr_short`)
contain underscores, and `<strategy>` values (`bpe_vanilla`, `gt_guided`,
`gt_weighted`, `gt_combined`, `random_tokens`, `freq_tokens`,
`gt_random_init`, `kmer`, `snr` — the full enum is
`TOKENIZATION_STRATEGIES` in `src/config_schema.py:16-24`) do too. The
reliable decomposition is:

1. Strip the trailing `_seed(\d+)$` → that's the seed.
2. For `satpilot`, additionally strip a trailing `_N(\d+)` before the seed →
   that's the saturation-pilot token budget.
3. **Don't parse the rest — read `resolved_config.yaml` in the same
   directory instead.** It has `experiment_id`, `model.name`, `dataset.name`,
   `tokenization.strategy`, and `training.seed` as structured YAML fields.
   This is far more robust than regex-splitting a name built from two
   underscore-containing free-text fields. Every single completed run has
   this file (it's written *before* training starts, so it exists even for
   crashed runs).

### `raw_metrics.json` schema

Flat JSON, one object, produced by `scripts/run_experiment.py` (HF Trainer
`evaluate()` output plus 4 fields appended in `run_experiment.py`):

```json
{
  "test_loss": float,
  "test_accuracy": float,
  "test_f1_macro": float,
  "test_mcc": float,
  "test_precision_macro": float,
  "test_recall_macro": float,
  "test_runtime": float,          // seconds, HF Trainer's own timer
  "test_samples_per_second": float,
  "test_steps_per_second": float,
  "train_time_s": float,          // wall-clock, src/training/callbacks.py ComputeOverheadCallback
  "gpu_memory_mb": float,         // peak, same callback
  "inference_time_s": float,      // src/training/callbacks.py InferenceTimer
  "num_test_examples": int,
  "tokenization_time_s": float,   // ONLY present in runs completed after ~2026-07-07 02:47 UTC
  "num_parameters": int           // ONLY present in runs completed after ~2026-07-07 02:47 UTC — sum(p.numel() for p in model.parameters())
}
```

If a script needs `num_parameters`/`tokenization_time_s` for older runs, they
are simply absent (`.get(...)` with no fallback needed — the number itself
isn't recoverable post-hoc for `tokenization_time_s`, but `num_parameters` can
be recomputed from `model.architecture` + `checkpoint/config.json` if truly
needed).

### `results.csv` schema

Long format, one row per metric (5 rows per run — accuracy, f1_macro, mcc,
precision_macro, recall_macro; see `src/training/evaluation.py:13-17` for the
canonical metric set):

```
task,model,tokenization,seed,metric_name,metric_value,train_time_s,inference_time_s,gpu_memory_mb,tokenization_time_s,num_parameters
reslens_amr_long,seqLens_89M,bpe_vanilla,1,accuracy,0.9559645087085114,1207.33,10.79,22182.0,0.024,89197069
```

`task`/`model`/`tokenization`/`seed` here are the clean, already-parsed
values (no need to regex `experiment_id` if you're reading `results.csv`
directly — this is usually the easier file to build tables from).
`train_time_s`/`inference_time_s`/`gpu_memory_mb`/`tokenization_time_s`/`num_parameters`
are duplicated across all 5 rows of a run (they're per-run, not per-metric).

### `motif_coverage.json` (only present for GT-token strategies)

```
benchmarking/results/<experiment_id>/seed_<seed>/motif_coverage.json
```

```json
{
  "mean_gt_char_fraction": float,
  "mean_gt_token_count": float,
  "num_sequences": int,           // test-set sequences scored
  "intact_count": int,
  "fragmented_count": int,
  "preservation_rate": float
}
```

Produced by `src/analysis/motif_coverage.py` (`corpus_coverage` /
`motif_preservation_rate`), only computed when the run has a motif list
(`gt_guided`, `gt_weighted`, `gt_combined`, `gt_random_init`, `random_tokens`
— not `bpe_vanilla`/`kmer`/`snr`/`freq_tokens`). As of this writing 194 exist;
discover the same way as `raw_metrics.json` (`find -L ... -name
motif_coverage.json`).

---

## 2. Statistical selection outputs (`/data/gt_benchmarks/<task>/`)

This is Path A of the token-selection pipeline. Token-selection methodology
is not included in this release; see manuscript Methods. This section
documents only output file locations and schemas (the "where"), not the
selection algorithm (the "how").

### Per-task directory tree

```
/data/gt_benchmarks/<task>/
├── fasta/
│   ├── <class_id>.fasta                # one FASTA file per class label
│   └── class_manifest.tsv              # canonical seq-count / seq-length source, see §6
├── kmers/
│   └── unique_kmers.tsv                # KMC chain-subtraction output (pre-statistical-test)
├── tokens/
│   ├── augment_tokens.tsv / .txt       # legacy pre-statistical-selection candidate token dump
│   └── prioritize_tokens.tsv / .txt
└── selection/
    ├── enrichment_results_exclusive.tsv
    ├── enrichment_results_enriched.tsv       # <- GT augmentation is sourced from here (enriched mode)
    ├── selected_kmers_exclusive.tsv
    ├── selected_kmers_enriched.tsv
    ├── permutation_results.json              # exclusive-mode permutation test only
    ├── diagnostics/
    │   ├── kmer_count_distributions.tsv          (+ _enriched variant)
    │   ├── volcano_data.tsv                       (+ _enriched variant)
    │   ├── per_class_summary.tsv                  (+ _enriched variant)
    │   ├── selection_summary.json                 (+ _enriched variant)
    │   └── saturation_data.tsv                    (+ _enriched variant)
    └── token_lists/
        ├── augment_tokens_{seqlens,dnabert2}_N{10,25,50,100,200,500}.txt
        └── prioritize_tokens_{seqlens,dnabert2}_N{10,25,50,100,200,500}.txt
```

**Auto-discovery**: a task has completed statistical selection iff
`/data/gt_benchmarks/<task>/selection/selected_kmers_enriched.tsv` exists.

```bash
find /data/gt_benchmarks -maxdepth 3 -path '*/selection/selected_kmers_enriched.tsv'
```

`16s` currently has no `selection/` subdir (running on a separate instance)
— this glob correctly returns nothing for it until that changes, no
special-casing needed.

### Batch summary (all tasks, one file)

```
/data/gt_benchmarks/token_selection_summary.json
```

```json
{"results": [
  {"task": str, "elapsed_s": float, "real_significant_count": int,
   "enriched_significant_count": int, "permutation_mean": float,
   "empirical_p_value": float, "conclusion": "significant"|"weak_signal"}
  , ...
]}
```

Produced by the token-selection pipeline's batch driver (not included in
this release — see README's Code Availability section). Regenerating it
requires that tooling; it re-discovers tasks from
`/data/gt_benchmarks/*/fasta/` itself, so this file's staleness is bounded
by "was the batch driver rerun," not by a hardcoded task list.

### Column schemas

**`enrichment_results_{exclusive,enriched}.tsv`** (one row per k-mer × class
tested):
```
kmer  k  class  count_in_class  count_in_others  total_seqs_class  total_seqs_others  p_value  fdr  log_odds  significant
```

**`selected_kmers_{exclusive,enriched}.tsv`** (subset of the above that
passed FDR + `log_odds > 0`, plus vocab-membership/selection flags):
```
kmer  k  class  count_in_class  count_in_others  p_value  fdr  log_odds  rank_in_class  in_bpe_vocab_seqlens  in_bpe_vocab_dnabert2  selected_augment  selected_prioritize_seqlens  selected_prioritize_dnabert2
```

**`permutation_results.json`** (exclusive mode only):
```json
{
  "n_permutations": 100,
  "real_significant_count": int,
  "permutation_counts": [int, ...],   // one per permutation
  "permutation_mean": float,
  "permutation_std": float,
  "empirical_p_value": float,
  "conclusion": "significant" | "weak_signal",
  "task": str
}
```

**`diagnostics/kmer_count_distributions{,_enriched}.tsv`**:
```
kmer  k  class  count  frequency
```

**`diagnostics/volcano_data{,_enriched}.tsv`**:
```
kmer  k  class  log_odds  significant  neg_log10_fdr
```

**`diagnostics/per_class_summary{,_enriched}.tsv`** (one row per class —
useful for per-class n and top motif, distinct from `class_manifest.tsv`'s
raw sequence-length stats):
```
class  n_sequences  total_kmers_tested  significant_kmers  median_log_odds  max_log_odds  top_kmer  top_kmer_log_odds
```

**`diagnostics/selection_summary{,_enriched}.json`**:
```json
{
  "task": str, "n_classes": int, "total_kmers_tested": int,
  "significant_kmers": int,
  "significant_per_class": {"<class_id>": int, ...},
  "k_distribution_of_significant": {"<k>": int, ...},
  "median_log_odds": float, "max_log_odds": float,
  "overlap_with_seqlens_vocab": int, "overlap_with_dnabert2_vocab": int,
  "augment_candidates": int,
  "prioritize_candidates_seqlens": int, "prioritize_candidates_dnabert2": int
}
```

**`diagnostics/saturation_data{,_enriched}.tsv`** (this is the *statistical*
saturation curve — which k-mers get included as N grows, NOT downstream model
performance; see §4 for the *empirical* training-based saturation study):
```
kmer  k  class  log_odds  rank  included_at_N_10  included_at_N_25  included_at_N_50  included_at_N_100  included_at_N_200  included_at_N_500
```

**`token_lists/{augment,prioritize}_tokens_{seqlens,dnabert2}_N{...}.txt`**:
plain text, one token per line. Both variants are genuinely **model-specific**:
for each significant
k-mer, `augment_tokens_<model>_N{n}.txt` keeps it only if it is **not**
already in that model's base BPE vocab (a true vocabulary addition);
`prioritize_tokens_<model>_N{n}.txt` keeps it only if it **is** already in
that model's vocab (an existing token whose training weight/selection should
be prioritized, not a new addition). The two model variants of the same file
differ by a handful of tokens at the margin — do not assume they're
interchangeable or that one can stand in for the other.

**`fasta/class_manifest.tsv`** — see §6, this is the dataset-metadata source.

**`kmers/unique_kmers.tsv`**:
```
kmer  class  k  count
```

---

## 3. Final token lists (N=500, the ones models actually train against)

```
benchmarking/results/motifs/<task>_guided.txt        # gt_guided / gt_random_init motifs_path target
benchmarking/results/motifs/<task>_weighted.txt       # gt_weighted (only 3 tasks — see below)
benchmarking/results/motifs/<task>_combined.txt        # gt_combined = union(guided, weighted), dedup
```

Global N = **500** for every task, chosen from the saturation pilot (§4).

`_weighted.txt`/`_combined.txt` currently exist **only** for the 3 custom
tasks used in the `gt_variants` supplementary study
(`cds_vs_noncds`, `reslens_amr_long`, `reslens_amr_short`) —
`precompute_weighted_tokens.py --source zero_shot`, `seqLens_89M` only. GUE
tasks have no `_weighted`/`_combined` file because `gt_weighted`/`gt_combined`
were never in `MAIN_STRATEGIES` for any model (only `gt_guided` is used in
the `main` sweep for GUE).

**Auto-discovery**:
```bash
ls benchmarking/results/motifs/*_guided.txt   # one per task with a finalized N=500 vocab
```

---

## 4. Saturation pilot (empirical, training-based — picks the N in §3)

Pilot configs: 3 tasks (`cds_vs_noncds`, `reslens_amr_short`,
`gue_fungi_species_20`) × N ∈ {100, 250, 500, 750, 1000} × single seed (0),
`seqLens_89M` only, `gt_guided` only.

**Per-N token lists** (input side):
```
benchmarking/results/motifs/saturation_pilot/<task>_N<n>.txt
```

**Per-N training results** (output side — same shape as §1, just under the
`satpilot` prefix):
```
benchmarking/results/satpilot_seqLens_89M_gt_guided_<task>_N<n>_seed0/seed_0/results.csv
```

The tooling that reads these pilot results and picks the global N (the
elbow/knee analysis referenced in §3) is not included in this release; see
manuscript Methods.

---

## 5. Sweep config → results directory mapping

```
benchmarking/configs/experiments/generated/{main,ablation,gt_variants,saturation_pilot}/<experiment_id>.yaml
                                            ↓  (ExperimentConfig.from_yaml(path).output_dir)
benchmarking/results/<experiment_id>/seed_<seed>/
```

The mapping is a pure function of the config file's own `experiment_id` +
`training.seed` fields (`src/config_schema.py:100-101` —
`Path(output_root) / experiment_id / f"seed_{seed}"`) — the filename of the
yaml itself is always `<experiment_id>.yaml`, so config path and results path
are always derivable from each other without opening the file, but
**opening `resolved_config.yaml` in the results dir is the robust way** to
recover the full model/dataset/tokenization/training config actually used
(as opposed to `configs/experiments/generated/.../<id>.yaml`, which is the
*intended* config — identical in practice, but `resolved_config.yaml` is
written by `run_experiment.py` at the start of the actual run and is what
you want if the two ever diverge, e.g. mid-sweep code/config changes).

**Directory-name category prefix ↔ subdirectory**: `main_*` lives in
`generated/main/`, `ablation_*` in `generated/ablation/`, `gtvariant_*` in
`generated/gt_variants/`, `satpilot_*` in `generated/saturation_pilot/` — the
prefix always matches, so you can also go prefix → subfolder without reading
anything.

**Completion check for a given config**:
```python
from pathlib import Path
import yaml

def is_done(config_path: Path) -> bool:
    cfg = yaml.safe_load(config_path.read_text())
    out = Path(cfg["output_root"]) / cfg["experiment_id"] / f"seed_{cfg['training']['seed']}"
    return (out / "results.csv").exists()
```

**Known stale/orphaned results** (do NOT count these as part of the current
429-config sweep even though they physically exist under `results/`):
`gtvariant_seqLens_89M_gt_combined_reslens_amr_{long,short}_seed{1-4}` and
`gtvariant_seqLens_89M_gt_weighted_cds_vs_noncds_seed{1-4}` (from when
`GT_VARIANT_SEEDS` was multi-seed, before being cut to `[0]`), and
`satpilot_..._N{10,25,50,200}_seed0` for tasks now using the
`{100,250,500,750,1000}` grid. **The robust fix**: only trust a results dir
if a corresponding config yaml still exists under
`configs/experiments/generated/`; anything in `results/` with no matching
config file is a leftover from a prior sweep iteration, not a task-list gap.

---

## 6. Dataset metadata (num_classes, num_sequences, sequence lengths)

**Two sources, both authoritative for different things:**

1. **`num_classes`, HF/GUE/GBM source path, text/label column names** — static
   config, one YAML per task:
   ```
   benchmarking/configs/datasets/<task>.yaml               # custom tasks (cds_vs_noncds, reslens_amr_{short,long}, 16s_genus, gbm_*)
   benchmarking/configs/datasets/gue/gue_<subtask>.yaml     # every GUE subtask (31 files, not just the 8 narrowed ones)
   ```
   Fields (`DatasetConfig` in `src/config_schema.py:44-55`): `name, source,
   path, text_column, label_column, num_classes, task_type, seq_length,
   train_split, val_split, test_split, subtask`. `seq_length` is usually
   `null` (variable-length) except GBM tasks, which fix it (e.g.
   `cds_vs_noncds`: `seq_length: 200`).

   Programmatic registry (for the *set* of known GUE/GBM subtasks and their
   `num_classes` — use only for cross-checking, not as the results task
   list): `src/data/benchmark_tasks.py` — `GUE_TASKS` (dict, 27 supported
   subtasks + `GUE_UNSUPPORTED_TASKS` list of 6 sequence-pair EPI_* tasks the
   loader can't handle), `GBM_TASKS` (dict, 6 subtasks).

2. **Actual sequence counts and length stats per class** (ground truth,
   measured from the real extracted data, not the HF dataset card):
   ```
   /data/gt_benchmarks/<task>/fasta/class_manifest.tsv
   ```
   ```
   class  num_sequences  min_len  max_len  mean_len
   ```
   Sum `num_sequences` across all classes for the task total. This file only
   exists for tasks that have gone through FASTA extraction (i.e. the same
   38 tasks with statistical selection, §2) — it does not cover `16s_genus`
   on this instance. One row per class label (int, matching the `.fasta`
   filename it summarizes).

---

## 7. Model metadata

**Static** (`MODELS` dict, `scripts/generate_sweep_configs.py:26-31`):

| name | hf_path | conda_env | architecture | max_length |
|---|---|---|---|---|
| `seqLens_89M` | `omicseye/seqLens_4096_512_89M-at-base-multi` | `mgx_seqlens` | `bert` | 512 |
| `DNABERT2_117M` | `zhihan1996/DNABERT-2-117M` | `mgx_dnabert` | `bert` | 512 |
| `NTv2` | `InstaDeepAI/nucleotide-transformer-v2-100m-multi-species` | `mgx_ntv2` | `kmer` | 512 |
| `NTv3` | `InstaDeepAI/NTv3_100M_pre` | `mgx_nt` | `snr` | 512 (needs divisible-by-128) |

Per-run copy of the same 5 fields (plus `embedding_attr_path`):
`resolved_config.yaml`'s `model:` block, any results dir (§1).

**Parameter counts** — do not hardcode, these vary by tokenizer vocab size
(added tokens change embedding matrix size) — read per-run from:
```
benchmarking/results/<experiment_id>/seed_<seed>/raw_metrics.json  →  "num_parameters"   (runs after 2026-07-07 02:47 UTC)
benchmarking/results/<experiment_id>/seed_<seed>/results.csv        →  num_parameters column (same coverage)
```
For older runs missing this field, recompute from
`checkpoint/config.json`'s architecture fields if truly needed, or just
exclude — it's a nice-to-have, not blocking.

**Tokenizer vocab size actually used** (base + any added GT/random/freq
tokens) — per-run, not static, since it depends on `tokenization.strategy`
and `tokenization.num_tokens`:
```
benchmarking/results/<experiment_id>/seed_<seed>/checkpoint/config.json  →  "vocab_size"
```
Example: `bpe_vanilla` seqLens run → `vocab_size: 4096` (base BPE, no
additions). `gt_guided` run with N=1000 → `vocab_size: 5096` (4096 + 1000
added tokens) — confirms the added-token count directly; don't assume it
always equals exactly N from §3's motif file length (`num_tokens: null` in
config means "use however many the motif file/strategy produced," which can
differ slightly from the requested N due to dedup against existing vocab).

---

## 8. Summary / aggregated files already produced

| File | Produced by | Contents |
|---|---|---|
| `/data/gt_benchmarks/token_selection_summary.json` | token-selection pipeline (not included in this release) | Batch summary across all tasks with completed token selection — see §2 schema. |
| No aggregated `results.csv`-across-all-experiments file exists yet | — | Build by concatenating every `benchmarking/results/<id>/seed_<n>/results.csv` found via §1's glob — nothing currently pre-aggregates this, so a `build_all.py` needs to do its own concat/pivot. |

---

## Task ordering/grouping for figures (the one thing that's allowed to be hardcoded)

Per the instructions this manifest was written for: everything above must be
**discovered from the filesystem**. The only hardcoded piece should be
presentation order:

1. **Custom tasks first** (fixed order, these are the paper's primary tasks):
   `cds_vs_noncds`, `reslens_amr_short`, `reslens_amr_long`, then `16s_genus`
   once it lands.
2. **GUE tasks after**, sorted by enriched-mode significant k-mer count
   (descending or ascending — pick one and apply consistently), reading the
   count from `/data/gt_benchmarks/token_selection_summary.json`
   (`enriched_significant_count` field) — this JSON is produced by the
   token-selection pipeline (not included in this release) and will include
   newly landed GUE tasks automatically once that pipeline is rerun for them.

A minimal ordering helper:
```python
import json
summary = json.load(open("/data/gt_benchmarks/token_selection_summary.json"))
enriched_count = {r["task"]: r["enriched_significant_count"] for r in summary["results"]}
CUSTOM_ORDER = ["cds_vs_noncds", "reslens_amr_short", "reslens_amr_long", "16s_genus"]

def task_sort_key(task_name: str):
    if task_name in CUSTOM_ORDER:
        return (0, CUSTOM_ORDER.index(task_name))
    return (1, -enriched_count.get(task_name, -1))  # GUE tasks, descending by k-mer count; unknown tasks sort last within group
```
