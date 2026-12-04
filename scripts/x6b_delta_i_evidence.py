"""X6b: which increment ΔI did the NeurIPS runs use, and how does it relate to RelBench's splits?

For every task it reads RelBench's ``val_timestamp``, ``test_timestamp`` and ``timedelta`` (Δw),
then derives the update grid twice:

* legacy: the exact algorithm of ``ContinuousWrapper.get_splits`` as the NeurIPS runs called it
  (``experiments/continuous_learning/continuous_learning.py:395``, no argument), re-implemented
  below on the native train+val+test tables so every intermediate step can be reported;
* calendar: horizons ``t_val - k * (t_test - t_val)``, counted back from ``t_val``, with a
  partial first increment dropped (decision A6).

Outputs ``results/tables/X6b_delta_i_evidence.csv`` (one row per task) and
``results/tables/X6b_delta_i_splits.json`` (every split timestamp of both grids).

Needs only the cached RelBench task tables; no GPU.
"""

from __future__ import annotations

import argparse
import json
import math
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


def legacy_splits(times: pd.Series, t_val: pd.Timestamp, t_test: pd.Timestamp) -> dict:
    """``ContinuousWrapper.get_splits()`` step by step. ``times`` = sorted anchor time per row."""
    val_delta = t_test - t_val
    stamps = pd.DatetimeIndex(times.unique()).sort_values()

    # Step 1: walk back from t_val over the anchors that exist; take the first anchor at least
    # val_delta before the previous split.
    splits = [t_test, t_val]
    prev = t_val
    for ts in reversed(stamps):
        if ts + val_delta <= prev:
            splits.append(ts)
            prev = ts
    splits.append(stamps[0])  # appended even if it already is the last split
    splits.reverse()

    # Step 2: drop a split when the rows since the last kept split number fewer than 10% of
    # the validation split's rows.
    arr = times.to_numpy()

    def rows(lo, hi):
        return int(((arr >= np.datetime64(lo)) & (arr < np.datetime64(hi))).sum())

    min_len = int(0.1 * rows(t_val, t_test))
    kept = [splits[0]]
    for s in splits[1:]:
        if rows(kept[-1], s) >= min_len:
            kept.append(s)
    return {"raw": splits, "kept": kept, "min_len": min_len, "n_anchor_stamps": len(stamps)}


def calendar_horizons(first_anchor: pd.Timestamp, t_val: pd.Timestamp, span: pd.Timedelta) -> list:
    """``t_val - k * span`` for k >= 0, keeping only full increments after the first anchor."""
    k_max = math.floor((t_val - first_anchor) / span)
    return [t_val - k * span for k in range(k_max, -1, -1)]


def days(td) -> float:
    return round(pd.Timedelta(td) / pd.Timedelta(days=1), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--datasets", nargs="*", default=list(TASKS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, detail = [], {}
    for ds_name in args.datasets:
        ds = get_dataset(ds_name, download=False)
        t_val, t_test = pd.Timestamp(ds.val_timestamp), pd.Timestamp(ds.test_timestamp)
        span = t_test - t_val
        for task_name in TASKS[ds_name]:
            task = get_task(ds_name, task_name, download=False)
            dw = pd.Timedelta(task.timedelta)
            tabs = {s: task.get_table(s, mask_input_cols=False) for s in ("train", "val", "test")}
            col = tabs["train"].time_col
            times = pd.concat([t.df[col] for t in tabs.values()]).sort_values().reset_index(drop=True)
            first_anchor = pd.Timestamp(times.iloc[0])

            leg = legacy_splits(times, t_val, t_test)
            kept = [pd.Timestamp(s) for s in leg["kept"]]
            gaps = [days(b - a) for a, b in zip(kept, kept[1:])]
            # Increments that end at or before t_val; the last two splits are t_val and t_test
            # whenever the filter keeps them.
            pre_val = [g for g, b in zip(gaps, kept[1:]) if b <= t_val]
            ends_native = kept[-2:] == [t_val, t_test]

            hor = calendar_horizons(first_anchor, t_val, span)
            rows.append(
                {
                    "database": ds_name,
                    "task": task_name,
                    "val_timestamp": t_val.date().isoformat(),
                    "test_timestamp": t_test.date().isoformat(),
                    "delta_w_days": days(dw),
                    "val_split_span_days": days(span),
                    "first_anchor": first_anchor.date().isoformat(),
                    "anchor_timestamps": leg["n_anchor_stamps"],
                    # legacy (NeurIPS) grid
                    "legacy_step_before_filter_days": days(math.ceil(span / dw) * dw),
                    "legacy_min_rows_per_increment": leg["min_len"],
                    "legacy_splits_before_filter": len(leg["raw"]),
                    "legacy_splits": len(kept),
                    "legacy_increments": len(kept) - 1,
                    # continuous_learning.py:422 trains at splits[1..-2]; the last update is at t_val.
                    "legacy_updates": len(kept) - 2,
                    "legacy_first_split": kept[0].date().isoformat(),
                    "legacy_first_horizon": kept[1].date().isoformat(),
                    "legacy_last_horizon": kept[-2].date().isoformat(),
                    "legacy_ends_at_val_test": ends_native,
                    "legacy_delta_i_min_days": min(pre_val) if pre_val else None,
                    "legacy_delta_i_median_days": float(np.median(pre_val)) if pre_val else None,
                    "legacy_delta_i_mean_days": round(float(np.mean(pre_val)), 1) if pre_val else None,
                    "legacy_delta_i_max_days": max(pre_val) if pre_val else None,
                    # calendar grid counted back from t_val (A6)
                    "calendar_delta_i_days": days(span),
                    "calendar_first_horizon": hor[0].date().isoformat(),
                    "calendar_last_horizon": hor[-1].date().isoformat(),
                    "calendar_increments_before_val": len(hor) - 1,
                    "calendar_increments_incl_val_test": len(hor) + 1,
                    # One update per horizon, the last at t_val, as in the legacy count.
                    "calendar_updates": len(hor),
                }
            )
            detail[f"{ds_name}/{task_name}"] = {
                "legacy_raw": [str(pd.Timestamp(s).date()) for s in leg["raw"]],
                "legacy_kept": [str(s.date()) for s in kept],
                "calendar": [str(h.date()) for h in hor] + [str(t_test.date())],
            }
            print(rows[-1], flush=True)

    pd.DataFrame(rows).to_csv(out / "X6b_delta_i_evidence.csv", index=False)
    (out / "X6b_delta_i_splits.json").write_text(json.dumps(detail, indent=1))


if __name__ == "__main__":
    main()
