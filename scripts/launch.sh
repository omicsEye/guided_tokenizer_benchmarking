#!/usr/bin/env bash
# Launcher: runs a job manifest (config_path<TAB>conda_env per line, produced
# by run_sweep.py) grouped by conda env, parallelizing across GPUs within
# each env block.
#
# Usage:
#   bash benchmarking/scripts/launch.sh /tmp/jobs.tsv [num_gpus]
#
# Execution strategy (per README): process one conda env at a time to avoid
# env-switch overhead; within an env block, run up to num_gpus experiments
# concurrently, one per GPU.
set -euo pipefail

MANIFEST="${1:?usage: launch.sh <manifest.tsv> [num_gpus]}"
NUM_GPUS="${2:-$(nvidia-smi -L | wc -l)}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="${REPO_ROOT}/benchmarking/results/logs"
mkdir -p "${LOG_DIR}"

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# A plain `wait "${pids[@]}"` returns the exit status of the last-listed pid;
# under `set -e` a single failed job in a batch (e.g. a missing package)
# silently aborts the entire launcher, abandoning every remaining conda-env
# block with no error message. Wait on each pid individually instead so one
# bad job is reported and skipped rather than killing the whole sweep.
wait_batch() {
    local failed=0
    for pid in "$@"; do
        if ! wait "${pid}"; then
            failed=$(( failed + 1 ))
        fi
    done
    if (( failed > 0 )); then
        echo "  !! ${failed} job(s) in this batch failed (see per-job logs) — continuing"
    fi
}

# Unique, order-preserved list of envs present in the manifest.
mapfile -t ENVS < <(cut -f2 "${MANIFEST}" | awk '!seen[$0]++')

for ENV in "${ENVS[@]}"; do
    echo "=== Activating conda env: ${ENV} ==="
    conda activate "${ENV}"

    mapfile -t CONFIGS < <(awk -F'\t' -v e="${ENV}" '$2==e {print $1}' "${MANIFEST}")
    echo "=== ${#CONFIGS[@]} job(s) queued for ${ENV}, using ${NUM_GPUS} GPU(s) ==="

    slot=0
    pids=()
    for CFG in "${CONFIGS[@]}"; do
        gpu=$(( slot % NUM_GPUS ))
        job_name="$(basename "${CFG}" .yaml)"
        log_file="${LOG_DIR}/${job_name}.log"
        echo "  -> GPU ${gpu}: ${CFG} (log: ${log_file})"

        CUDA_VISIBLE_DEVICES="${gpu}" python "${REPO_ROOT}/benchmarking/scripts/run_experiment.py" \
            --config "${CFG}" > "${log_file}" 2>&1 &
        pids+=("$!")

        slot=$(( slot + 1 ))
        # Once we've dispatched one job per GPU, wait for the whole batch
        # before dispatching the next — simple fixed-size wave scheduling
        # (good enough at this scale; avoids overcommitting GPU memory).
        if (( slot % NUM_GPUS == 0 )); then
            wait_batch "${pids[@]}"
            pids=()
        fi
    done
    if (( ${#pids[@]} > 0 )); then
        wait_batch "${pids[@]}"
    fi

    conda deactivate
    echo "=== Finished env: ${ENV} ==="
done

echo "=== All jobs complete. Run collect_results.py to aggregate. ==="
