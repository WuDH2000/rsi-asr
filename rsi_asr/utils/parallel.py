"""Run a single-GPU worker on shards of a manifest, one process per GPU, and merge the outputs."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict, List

from .io import read_jsonl, write_jsonl


def run_sharded(make_cmd: Callable[[Path, Path], List[str]], rows: List[dict], work_dir: Path,
                num_gpus: int) -> Dict[str, dict]:
    """Split ``rows`` over ``num_gpus`` GPUs and run ``make_cmd(shard_input, shard_output)`` on each.

    Each worker reads ``shard_input`` and appends one JSON line per row to ``shard_output`` (workers resume
    from a partial output). The merged result is written to ``work_dir/merged.jsonl`` in the order of
    ``rows``; if that file exists the workers are not run again. The shard directories are deleted once the
    merged file is written.
    """
    work_dir = Path(work_dir)
    merged = work_dir / "merged.jsonl"
    if merged.is_file():
        return {r["id"]: r for r in read_jsonl(merged)}
    if not rows:
        write_jsonl(merged, [])
        return {}
    work_dir.mkdir(parents=True, exist_ok=True)
    num_gpus = max(1, min(num_gpus, len(rows)))
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 8
    threads = str(max(1, cpus // num_gpus))  # without a cap the workers oversubscribe the CPUs
    # worker g gets the g-th GPU visible to this process (ids or UUIDs from CUDA_VISIBLE_DEVICES, if set)
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if visible and len(visible) < num_gpus:
        raise RuntimeError(f"num_gpus={num_gpus} but CUDA_VISIBLE_DEVICES lists {len(visible)} devices")
    procs = []
    for g in range(num_gpus):
        shard = work_dir / f"shard{g}"
        shard.mkdir(exist_ok=True)
        write_jsonl(shard / "input.jsonl", rows[g::num_gpus])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[g] if visible else str(g), OMP_NUM_THREADS=threads,
                   MKL_NUM_THREADS=threads)
        with open(shard / "log.txt", "a") as logf:
            procs.append(subprocess.Popen(make_cmd(shard / "input.jsonl", shard / "output.jsonl"), env=env,
                                          stdout=logf, stderr=subprocess.STDOUT))
    failed = [g for g, p in enumerate(procs) if p.wait() != 0]
    if failed:
        raise RuntimeError(f"worker(s) {failed} failed, see {work_dir}/shard*/log.txt")
    out = {}
    for g in range(num_gpus):
        for r in read_jsonl(work_dir / f"shard{g}" / "output.jsonl"):
            out[r["id"]] = r
    missing = [r["id"] for r in rows if r["id"] not in out]
    if missing:
        raise RuntimeError(f"{len(missing)} rows missing from worker outputs in {work_dir}")
    out = {r["id"]: out[r["id"]] for r in rows}
    write_jsonl(merged, list(out.values()))
    for g in range(num_gpus):
        shutil.rmtree(work_dir / f"shard{g}")
    return out
