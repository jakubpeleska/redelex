"""R9-R12, R16, R19: the update grid of every task as chain_runner builds it, and what it costs.

For every task and increment ΔI it builds chain_runner's plan (no graph, no GPU) and counts:
updates up to ``t_val`` (the last one), how many of them train and how many carry the previous
model over because the increment adds no label, rows per increment, windows without a metric
(empty, or one class), which windows the last update is selected and reported on, and the
optimiser steps before any patience may stop under the rule
min(2,000, max(200, 10 passes over the newest increment)).

GPU hours use the per-step training time of the Oct benchmark
(``notebooks/methodology/out/bench``); they exclude validation and scoring.

Outputs ``R10_update_grids.csv`` (one row per task and ΔI) and ``R10_updates.csv`` (one row
per planned update).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.continuous_learning.chain_runner import (
    ChainConfig,
    build_context,
    eval_windows,
    min_steps_for,
    planned_episodes,
)

TASKS = {
    "rel-stack": ["post-votes", "user-badge", "user-engagement"],
    "rel-trial": ["site-success", "study-adverse", "study-outcome"],
    "rel-f1": ["driver-position", "driver-dnf", "driver-top3"],
    "rel-amazon": ["user-churn", "item-churn", "user-ltv", "item-ltv"],
    "rel-hm": ["user-churn", "item-sales"],
    "rel-ratebeer": ["beer-churn", "user-churn", "user-count", "brewer-dormant"],
}
# Increments besides ΔI = Δw (None), in days: rel-f1 at 1 and 5 years (R10), the frequency
# study's half year and year on rel-stack and rel-ratebeer (R19).
EXTRA_DELTA_I = {"rel-f1": [365, 1826], "rel-stack": [182, 365], "rel-ratebeer": [182, 365]}
FLAT_MIN, CAP = 2_000, 10_000


def describe(ds: str, task_name: str, delta_i, bench_dir: Path, cache: str, min_initial_rows: int):
    cfg = ChainConfig(ds, task_name, "scratch_all", 0, "/unused", delta_i_days=delta_i, cache_dir=cache,
                      min_initial_rows=min_initial_rows)
    ctx = build_context(cfg, graph=False)
    plan, rows, task = ctx.plan, ctx.rows, ctx.task
    t_val = ctx.last_update
    eps = planned_episodes(ctx, cfg)
    n_win = np.bincount(rows["window"].to_numpy(), minlength=plan.num_windows + 1)
    classification = task.task_type.value == "binary_classification"

    updates = []
    for ep in eps:
        new = ctx.wrapper.trainable(ep.update_time, after=ep.new_after).df
        first, report = eval_windows(ctx, cfg, ep)
        pos = int((new[task.target_col] > 0).sum()) if classification else None
        updates.append({
            "database": ds, "task": task_name, "delta_i_days": delta_i or task.timedelta.days,
            "update": ep.index, "update_time": ep.update_time.date().isoformat(),
            "new_rows": len(new), "new_positives": pos,
            "trains": len(new) > 0 or ep.index == 1,
            "min_steps": min_steps_for(cfg, len(new)),
            "selection_window": first, "report_window": report,
            "selection_rows": int(n_win[first]), "report_rows": int(n_win[report]),
            "skipped_windows": report - ep.index - 2,
        })
    u = pd.DataFrame(updates)
    trained = u[u.trains]
    later = u[u["update"] > 1]  # the first update holds the merged start of the timeline
    last = u.iloc[-1]
    last_ep = eps[-1]
    scored = np.arange(2, int(last.report_window) + 1)
    empty = int((n_win[scored] == 0).sum())
    undefined = int((~ctx.defined[scored]).sum())
    sel_lo, sel_hi = plan.window_bounds(int(last.selection_window))
    rep_lo, rep_hi = plan.window_bounds(int(last.report_window))
    step = pd.Timedelta(days=delta_i) if delta_i else task.timedelta
    row = {
        "database": ds, "task": task_name, "task_type": task.task_type.value,
        "delta_w_days": task.timedelta.days, "delta_i_days": step.days,
        "val_timestamp": t_val.date().isoformat(),
        "first_update": plan.update_times[0].date().isoformat(),
        "first_update_rows": int(u.new_rows.iloc[0]),
        "last_update": last_ep.update_time.date().isoformat(),
        "last_update_is_val": bool(last_ep.update_time == t_val),
        "updates": len(u),
        "updates_trained": int(len(trained)),
        "updates_carried_over": int(len(u) - len(trained)),
        "increment_rows_min": int(later.new_rows.min()) if len(later) else None,
        "increment_rows_median": float(later.new_rows.median()) if len(later) else None,
        "increment_rows_max": int(later.new_rows.max()) if len(later) else None,
        "windows_scored": len(scored),
        "windows_empty": empty,
        "windows_one_class": undefined - empty,
        "updates_selection_moved": int((u.selection_window != u["update"] + 1).sum()),
        "updates_report_moved": int((u.report_window != u["update"] + 2).sum()),
        "last_selection_window": f"{sel_lo.date()}..{sel_hi.date()}",
        "last_report_window": f"{rep_lo.date()}..{rep_hi.date()}",
        "last_selection_rows": int(last.selection_rows),
        "last_report_rows": int(last.report_rows),
        # Natural windows of the update at t_val, each a full increment inside the data.
        "last_windows_full": bool(last.skipped_windows == 0 and rep_lo + step <= plan.horizon_end),
        "data_end": plan.horizon_end.date().isoformat(),
        "steps_min_flat": int(len(trained) * FLAT_MIN),
        "steps_min_rule": int(trained.min_steps.sum()),
        "steps_cap": int(len(trained) * CAP),
        "updates_at_floor": int((trained.min_steps == cfg.min_steps_floor).sum()),
        "updates_below_flat": int((trained.min_steps < FLAT_MIN).sum()),
    }
    bench = bench_dir / f"{ds}__{task_name}__gpu.json"
    if bench.exists():
        sps = float(json.loads(bench.read_text())["s_per_step"])
        row["bench_s_per_step"] = round(sps, 4)
        for name in ("min_flat", "min_rule", "cap"):
            row[f"gpu_h_chain_{name}"] = round(row[f"steps_{name}"] * sps / 3600, 3)
    return row, updates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--cache", default=".cache")
    ap.add_argument("--bench", default="notebooks/methodology/out/bench")
    ap.add_argument("--datasets", nargs="*", default=list(TASKS))
    ap.add_argument("--min_initial_rows", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary, detail = [], []
    for ds in args.datasets:
        for task_name in TASKS[ds]:
            for delta_i in [None, *EXTRA_DELTA_I.get(ds, [])]:
                row, updates = describe(ds, task_name, delta_i, Path(args.bench), args.cache, args.min_initial_rows)
                summary.append(row)
                detail.extend(updates)
                print(json.dumps(row), flush=True)
                pd.DataFrame(summary).to_csv(out / "R10_update_grids.csv", index=False)
                pd.DataFrame(detail).to_csv(out / "R10_updates.csv", index=False)


if __name__ == "__main__":
    main()
