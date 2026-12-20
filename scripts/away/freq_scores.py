"""Item 7 (frequency study): score a chain per delta_w-window along the timeline, from the stored
per-row predictions. CPU only, read-only on the chain outputs.

    python freq_scores.py <out.parquet> <chain glob> [<chain glob> ...] [--seeds "[012]"] [--delay_days D] [--every M]

<chain glob> is relative to logs/rci/x19/out, e.g. "rel-f1__driver-dnf__*__frq-*".

The anchor dates lie delta_w apart, so one anchor date is one delta_w-window. A row with anchor
date a is served by the newest update with update time + delay <= a; the delay is delta_w unless
--delay_days is given (an update at t trains on labels up to t - delta_w and its model is first
used one window after t). Rows before the first such update have no serving model and are left out.
Output: one row per chain, seed and anchor date: rows, score, the serving update and its age in
windows. A date whose serving update has no stored prediction for some row is reported with
missing > 0 and no score.
--every M uses only every M-th update of a chain, counted back from its last planned one: this is
From Scratch(all) at an interval of M * delta_w, read from the stage-1 chain at delta_w."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("logs/rci/x19/out")


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def one(args) -> pd.DataFrame:
    seed_dir, delay_days, every = args
    chain_dir = seed_dir.parent
    db, task, mode, variant = chain_dir.name.split("__")
    meta = json.loads((seed_dir / "chain.json").read_text())
    dw = pd.Timedelta(meta["protocol"]["delta_w"])
    delay = dw if delay_days is None else pd.Timedelta(days=delay_days)
    rows = pd.read_parquet(chain_dir / "rows.parquet", columns=["__row__", "time", "target"])
    eps = [d for d in sorted(seed_dir.glob("ep*"), key=lambda d: int(d.name[2:])) if (d / "episode.json").exists()]
    if not eps:
        return pd.DataFrame()
    done = len(eps)
    if every > 1:
        eps = [d for d in eps if (meta["planned_updates"] - int(d.name[2:])) % every == 0]
    recs = [json.loads((d / "episode.json").read_text()) for d in eps]
    if not recs:
        return pd.DataFrame()
    binary = recs[0].get("metric") == "roc_auc"
    serve_from = (pd.DatetimeIndex([r["update_time"] for r in recs]) + delay).to_numpy()
    # serving update of each row: the newest one with update time + delay <= anchor date
    pos = np.searchsorted(serve_from, rows["time"].to_numpy(), side="right") - 1
    rows = rows.assign(serving=pos)[pos >= 0]
    out = []
    for i, part in rows.groupby("serving"):
        rec = recs[i]
        preds = pd.read_parquet(eps[i] / "preds.parquet").set_index("__row__")["pred"]
        p = preds.reindex(part["__row__"]).to_numpy(dtype=np.float64)
        t = part["target"].to_numpy(dtype=np.float64)
        when = part["time"].to_numpy()
        for a in np.unique(when):
            m = when == a
            missing = int(np.isnan(p[m]).sum())
            if missing:
                value = float("nan")
            else:
                value = auroc(t[m] > 0.5, p[m]) if binary else float(np.abs(t[m] - p[m]).mean())
            age = int(round((pd.Timestamp(a) - pd.Timestamp(rec["update_time"])) / dw))
            out.append((pd.Timestamp(a), int(m.sum()), missing, value, rec["episode"], age))
    f = pd.DataFrame(out, columns=["time", "rows", "missing", "value", "update", "age_windows"])
    f.insert(0, "seed", int(seed_dir.name[4:]))
    f.insert(0, "every", every)
    f.insert(0, "metric", recs[0].get("metric"))
    for i, (k, v) in enumerate((("chain", chain_dir.name), ("db", db), ("task", task), ("mode", mode), ("variant", variant))):
        f.insert(i, k, v)
    f["updates_done"] = done
    f["updates_planned"] = meta.get("planned_updates")
    return f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("globs", nargs="+")
    ap.add_argument("--seeds", default="*")
    ap.add_argument("--delay_days", type=float, default=None)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    seed_dirs = sorted({d for g in a.globs for d in ROOT.glob(f"{g}/seed{a.seeds}") if (d / "chain.json").exists()})
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as ex:
        frames = list(ex.map(one, [(d, a.delay_days, a.every) for d in seed_dirs], chunksize=1))
    F = pd.concat([f for f in frames if len(f)], ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    F.to_parquet(a.out, index=False)
    print(f"{len(seed_dirs)} chains x seeds, {len(F)} scored anchor dates, with missing predictions: {int((F.missing > 0).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
