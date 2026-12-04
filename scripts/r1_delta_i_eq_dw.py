"""R1: what the update grid looks like when the increment equals the task window (ΔI = Δw).

For every task it reads chain_runner's cached anchor table (anchors every Δw on the grid
through ``val_timestamp``, up to the last anchor whose label is complete) and reports, per
increment (= one anchor timestamp): row counts, class counts, how many increments are empty
or small, what a merge rule "at least N rows and at least M rows per class" does, and a
GPU-time estimate from the per-step times of the Oct benchmark
(``notebooks/methodology/out/bench``).

Outputs ``R1_delta_i_eq_dw.csv`` (one row per task) and ``R1_increments.csv`` (one row per
task and increment). Reads cached files only; no GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from relbench.datasets import get_dataset
from relbench.tasks import get_task

TASKS = {
    "rel-stack": ["post-votes", "user-badge", "user-engagement"],
    "rel-trial": ["site-success", "study-adverse", "study-outcome"],
    "rel-f1": ["driver-position", "driver-dnf", "driver-top3"],
    "rel-avito": ["ad-ctr", "user-clicks", "user-visits"],
    "rel-amazon": ["user-churn", "item-churn", "user-ltv", "item-ltv"],
    "rel-hm": ["user-churn", "item-sales"],
    "rel-ratebeer": ["beer-churn", "user-churn", "user-count", "brewer-dormant"],
}
MERGE_RULES = [(256, 0), (256, 10), (1000, 10), (1000, 50), (1000, 100)]
POLICIES = 6  # scratch-kall, finetune-p{1, 0.75, 0.5, 0.25, share}
MIN_STEPS, MAX_STEPS = 2_000, 10_000


def merge(rows: np.ndarray, pos: np.ndarray | None, n_min: int, m_min: int) -> list[int]:
    """Greedy forward merge; returns the number of grid increments in each merged one.

    A trailing group that never reaches the thresholds joins the previous one.
    """
    groups, size, r, p = [], 0, 0, 0
    for i in range(len(rows)):
        size += 1
        r += rows[i]
        if pos is not None:
            p += pos[i]
        ok = r >= n_min and (pos is None or min(p, r - p) >= m_min)
        if ok:
            groups.append(size)
            size, r, p = 0, 0, 0
    if size:
        if groups:
            groups[-1] += size
        else:
            groups.append(size)
    return groups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--cache", default=".cache")
    ap.add_argument("--bench", default="notebooks/methodology/out/bench")
    ap.add_argument("--datasets", nargs="*", default=list(TASKS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary, detail = [], []
    for ds_name in args.datasets:
        ds = get_dataset(ds_name, download=False)
        t_val, t_test = pd.Timestamp(ds.val_timestamp), pd.Timestamp(ds.test_timestamp)
        for task_name in TASKS[ds_name]:
            task = get_task(ds_name, task_name, download=False)
            dw = pd.Timedelta(task.timedelta)
            path = Path(args.cache) / ds_name / "anchors" / f"{task_name}__s{dw.days}d__p0d.parquet"
            df = pd.read_parquet(path, columns=[task.time_col, task.target_col])
            times = pd.to_datetime(df[task.time_col])
            classification = task.task_type.value == "binary_classification"

            first, last = times.min(), times.max()
            k_lo = int(np.floor((first - t_val) / dw))
            k_hi = int(np.floor((last - t_val) / dw))
            grid = pd.DatetimeIndex([t_val + k * dw for k in range(k_lo, k_hi + 1)])
            off_grid = int((~times.isin(grid)).sum())
            counts = times.value_counts().reindex(grid, fill_value=0).to_numpy()
            pos = None
            if classification:
                pos = (
                    df[task.target_col].astype(float).groupby(times.to_numpy()).sum()
                    .reindex(grid, fill_value=0).to_numpy()
                )
            before = grid < t_val
            for g, c, p in zip(grid, counts, pos if pos is not None else [None] * len(grid)):
                detail.append({"database": ds_name, "task": task_name, "anchor": g.date().isoformat(),
                               "before_val": bool(g < t_val), "rows": int(c),
                               "positives": None if p is None else int(p),
                               "negatives": None if p is None else int(c - p)})

            row = {
                "database": ds_name,
                "task": task_name,
                "task_type": task.task_type.value,
                "delta_w_days": dw.days,
                "val_timestamp": t_val.date().isoformat(),
                "test_timestamp": t_test.date().isoformat(),
                "first_anchor": first.date().isoformat(),
                "last_anchor": last.date().isoformat(),
                "rows": len(df),
                "rows_off_grid": off_grid,
                "increments_total": len(grid),
                "increments_before_val": int(before.sum()),
                "increments_from_val": int((~before).sum()),
                "rows_per_increment_min": int(counts.min()),
                "rows_per_increment_median": float(np.median(counts)),
                "rows_per_increment_max": int(counts.max()),
                "increments_empty": int((counts == 0).sum()),
                "increments_lt256": int((counts < 256).sum()),
                "increments_lt1000": int((counts < 1000).sum()),
                "last_empty": grid[counts == 0].max().date().isoformat() if (counts == 0).any() else None,
                "last_lt256": grid[counts < 256].max().date().isoformat() if (counts < 256).any() else None,
                "last_lt1000": grid[counts < 1000].max().date().isoformat() if (counts < 1000).any() else None,
            }
            if classification:
                neg = counts - pos
                nz = counts > 0
                row.update({
                    "positives_min": int(pos[nz].min()), "positives_median": float(np.median(pos[nz])),
                    "negatives_min": int(neg[nz].min()), "negatives_median": float(np.median(neg[nz])),
                    "increments_minority_lt10": int((np.minimum(pos, neg) < 10).sum()),
                    "increments_minority_lt50": int((np.minimum(pos, neg) < 50).sum()),
                })
            for n_min, m_min in MERGE_RULES:
                if m_min and not classification:
                    continue
                groups = np.array(merge(counts, pos, n_min, m_min))
                ends = np.cumsum(groups) - 1
                merged_ends = grid[ends[groups > 1]]
                key = f"merge_N{n_min}_M{m_min}"
                row[f"{key}_increments"] = len(groups)
                row[f"{key}_merged"] = int((groups > 1).sum())
                row[f"{key}_longest"] = int(groups.max())
                row[f"{key}_last_merged_end"] = merged_ends.max().date().isoformat() if len(merged_ends) else None

            bench_path = Path(args.bench) / f"{ds_name}__{task_name}__gpu.json"
            if bench_path.exists():
                bench = json.loads(bench_path.read_text())
                sps = float(bench["s_per_step"])
                # One update per non-empty increment that has a later window to be scored on.
                updates = int((counts > 0).sum()) - 1
                row.update({
                    "bench_s_per_step": round(sps, 4),
                    "bench_device": bench.get("device"),
                    "updates_unmerged": updates,
                    "gpu_h_per_chain_min_steps": round(updates * MIN_STEPS * sps / 3600, 2),
                    "gpu_h_per_chain_max_steps": round(updates * MAX_STEPS * sps / 3600, 2),
                    "gpu_h_6policies_3seeds_min_steps": round(updates * MIN_STEPS * sps / 3600 * POLICIES * 3, 1),
                    "gpu_h_6policies_3seeds_max_steps": round(updates * MAX_STEPS * sps / 3600 * POLICIES * 3, 1),
                })
            summary.append(row)
            print(json.dumps(row), flush=True)

    pd.DataFrame(summary).to_csv(out / "R1_delta_i_eq_dw.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "R1_increments.csv", index=False)


if __name__ == "__main__":
    main()
