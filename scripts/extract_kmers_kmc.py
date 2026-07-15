#!/usr/bin/env python
"""KMC-based class-specific unique k-mer extraction.

For each k in [k_min, k_max] and each class C in a task's per-class FASTA
directory (written by prepare_fasta.py):
  1. kmc -k<k> -ci<min_count> -fm <class.fasta> <db> <tmp_dir>   (count k-mers in C)
  2. Chain-subtract every other class's db from C's db via
     `kmc_tools simple ... kmers_subtract ...` (N-1 subtract ops for N classes,
     the expensive part for multi-class tasks) -> a db containing only
     k-mers present in C and absent from every other class (hard
     presence/absence uniqueness, matching prepare_fasta.py's binary case
     naturally as a 1-subtract special case).
  3. kmc_dump the final db to text, parse into (kmer, class, k, count) rows.

Output: /data/gt_benchmarks/<task_name>/kmers/unique_kmers.tsv
Per-class per-k KMC databases are written under kmers/dbs/ and deleted
after use by default (they're large and regeneratable — pass
--keep-intermediate to retain them for debugging).

This is the CPU-bound offline step noted to take 6-24h for large corpora;
classes are processed in parallel (--max-workers) since KMC itself is
single-job-at-a-time per class.

Usage:
    python benchmarking/scripts/extract_kmers_kmc.py --task-name cds_vs_noncds --k-min 4 --k-max 8
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DATA_ROOT = Path("/data/gt_benchmarks")


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nstdout: {result.stdout}\nstderr: {result.stderr}")


def kmc_count(fasta_path: Path, k: int, db_prefix: Path, tmp_dir: Path, min_count: int, threads: int, memory_gb: int) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # -b: count literal (forward-strand) k-mers, NOT KMC's default canonical
    # form (which folds a k-mer and its reverse complement into one counter
    # under whichever is lexicographically smaller). We want literal
    # substrings — a tokenizer will never see a reverse-complement token
    # that isn't literally present in the input sequence.
    run(["kmc", f"-k{k}", f"-ci{min_count}", "-fm", "-b", f"-t{threads}", f"-m{memory_gb}",
         str(fasta_path), str(db_prefix), str(tmp_dir)])


def kmc_subtract(db_a: Path, db_b: Path, result: Path) -> None:
    run(["kmc_tools", "simple", str(db_a), str(db_b), "kmers_subtract", str(result)])


def kmc_dump(db_prefix: Path, out_txt: Path) -> None:
    run(["kmc_dump", str(db_prefix), str(out_txt)])


def remove_db(prefix: Path) -> None:
    for ext in (".kmc_pre", ".kmc_suf"):
        p = Path(str(prefix) + ext)
        if p.exists():
            p.unlink()


def count_class_k(
    task_name: str, class_name: str, k: int, min_count: int, threads: int, memory_gb: int,
) -> None:
    """Phase 1: build one class's base k-mer count db. Run for ALL classes
    and awaited (barrier) before phase 2, since phase 2 reads every other
    class's base db — running both phases in one parallel pool would race
    (class A's subtract step could run before class B's base db exists)."""
    fasta_dir = DATA_ROOT / task_name / "fasta"
    work_dir = DATA_ROOT / task_name / "kmers" / "dbs" / f"k{k}" / class_name
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_dir / "tmp"
    base_db = work_dir / "base"
    kmc_count(fasta_dir / f"{class_name}.fasta", k, base_db, tmp_dir, min_count, threads, memory_gb)


def subtract_class_k(
    task_name: str, class_name: str, all_classes: list[str], k: int,
) -> list[tuple[str, str, int, int]]:
    """Phase 2: chain-subtract every other (already-built) class base db
    from this class's base db, dump the result, parse into rows. Requires
    every class's base db from count_class_k to already exist on disk AND
    to remain on disk until every class's chain has finished — deleting a
    class's base db as soon as ITS OWN chain finishes (as an earlier
    version of this script did) races against other classes' chains still
    reading it, since all classes subtract in parallel and finish at
    different times. Cleanup is therefore deferred to a separate phase 3,
    after a full barrier on phase 2."""
    work_dir = DATA_ROOT / task_name / "kmers" / "dbs" / f"k{k}" / class_name
    base_db = work_dir / "base"

    others = [c for c in all_classes if c != class_name]
    current = base_db
    for i, other in enumerate(others):
        other_db = DATA_ROOT / task_name / "kmers" / "dbs" / f"k{k}" / other / "base"
        result = work_dir / f"step{i}"
        kmc_subtract(current, other_db, result)
        current = result

    dump_path = work_dir / "unique.txt"
    kmc_dump(current, dump_path)

    rows = []
    with open(dump_path) as f:
        for line in f:
            kmer, count = line.strip().split("\t")
            rows.append((kmer, class_name, k, int(count)))

    return rows


def cleanup_class_k(task_name: str, class_name: str, k: int) -> None:
    """Phase 3: delete a class's base db, chain-subtract intermediates, and
    dump file. Only safe to call after EVERY class's subtract_class_k for
    this k has completed (see subtract_class_k docstring)."""
    work_dir = DATA_ROOT / task_name / "kmers" / "dbs" / f"k{k}" / class_name
    base_db = work_dir / "base"
    shutil.rmtree(work_dir / "tmp", ignore_errors=True)
    for step_db in work_dir.glob("step*"):
        if step_db.suffix in (".kmc_pre", ".kmc_suf"):
            step_db.unlink()
    remove_db(base_db)
    dump_path = work_dir / "unique.txt"
    if dump_path.exists():
        dump_path.unlink()
    if work_dir.exists() and not any(work_dir.iterdir()):
        work_dir.rmdir()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-name", required=True, help="matches the dir under /data/gt_benchmarks/<task_name>/fasta")
    parser.add_argument("--k-min", type=int, default=4)
    parser.add_argument("--k-max", type=int, default=12)
    parser.add_argument("--min-count", type=int, default=1, help="KMC -ci threshold: minimum in-class occurrence count")
    parser.add_argument("--threads-per-job", type=int, default=2)
    parser.add_argument("--memory-per-job-gb", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args()

    fasta_dir = DATA_ROOT / args.task_name / "fasta"
    manifest = fasta_dir / "class_manifest.tsv"
    if not manifest.exists():
        sys.exit(f"No class_manifest.tsv at {manifest} — run prepare_fasta.py first")

    classes = []
    with open(manifest) as f:
        next(f)
        for line in f:
            classes.append(line.split("\t")[0])
    print(f"Task {args.task_name}: {len(classes)} classes, k={args.k_min}..{args.k_max}")
    if len(classes) > 50:
        print(f"WARNING: {len(classes)} classes means {len(classes)-1} subtract ops PER CLASS PER K "
              f"({len(classes)*(len(classes)-1)} total ops per k) — this is the expensive multi-class case.")

    out_dir = DATA_ROOT / args.task_name / "kmers"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tsv = out_dir / "unique_kmers.tsv"

    all_rows = []
    t0 = time.time()
    for k in range(args.k_min, args.k_max + 1):
        k_start = time.time()

        # Phase 1: count k-mers per class (barrier — every class's base db
        # must exist before any class starts subtracting others' dbs).
        with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(count_class_k, args.task_name, c, k, args.min_count,
                            args.threads_per_job, args.memory_per_job_gb): c
                for c in classes
            }
            for fut in as_completed(futures):
                c = futures[fut]
                try:
                    fut.result()
                except Exception as e:
                    sys.exit(f"k={k} class={c}: kmc count FAILED — {e}")

        # Phase 2: chain-subtract every other class from each class's db.
        # Barrier — every class's chain must finish (still reading every
        # other class's base db) before phase 3 deletes anything.
        with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(subtract_class_k, args.task_name, c, classes, k): c
                for c in classes
            }
            for fut in as_completed(futures):
                c = futures[fut]
                try:
                    rows = fut.result()
                    all_rows.extend(rows)
                    print(f"  k={k} class={c}: {len(rows)} unique k-mers")
                except Exception as e:
                    print(f"  k={k} class={c}: FAILED — {e}", file=sys.stderr)

        # Phase 3: cleanup, now that every class's chain has finished.
        if not args.keep_intermediate:
            with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
                futures = [pool.submit(cleanup_class_k, args.task_name, c, k) for c in classes]
                for fut in as_completed(futures):
                    fut.result()

        print(f"k={k} done in {time.time()-k_start:.1f}s")

    with open(out_tsv, "w") as f:
        f.write("kmer\tclass\tk\tcount\n")
        for kmer, cls, k, count in all_rows:
            f.write(f"{kmer}\t{cls}\t{k}\t{count}\n")

    print(f"Wrote {len(all_rows)} (kmer,class,k) rows to {out_tsv} in {time.time()-t0:.1f}s total")


if __name__ == "__main__":
    main()
