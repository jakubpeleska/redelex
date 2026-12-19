"""Stage 1 (X19): exact score of every update on every window it was scored on,
recomputed from the stored per-row predictions. Read-only on the chain outputs.

Writes scores.parquet: one row per chain, seed, update and window."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/rci/x19/out")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/stage1")
# Optional: only chains matching this pattern, and only these seeds (a glob such as "[012]").
PATTERN = sys.argv[3] if len(sys.argv) > 3 else "*"
SEEDS = sys.argv[4] if len(sys.argv) > 4 else "*"


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def first(d):
    return next(iter(d.values())) if isinstance(d, dict) and d else None


def one(seed_dir: Path) -> pd.DataFrame:
    chain_dir = seed_dir.parent
    db, task, mode, variant = chain_dir.name.split("__")
    rows = pd.read_parquet(chain_dir / "rows.parquet", columns=["__row__", "target", "window", "holdout"])
    index = pd.Index(rows["__row__"].to_numpy())
    target = rows["target"].to_numpy(dtype=np.float64)
    window = rows["window"].fillna(-1).to_numpy(dtype=np.int64)
    holdout = rows["holdout"].to_numpy(dtype=bool)
    out = []
    for ep in sorted(seed_dir.glob("ep*")):
        rec = json.loads((ep / "episode.json").read_text())
        pp = ep / "preds.parquet"
        if not pp.exists():
            continue
        preds = pd.read_parquet(pp)
        if len(preds) == 0:
            continue
        pos = index.get_indexer(preds["__row__"].to_numpy())
        assert (pos >= 0).all(), f"unknown rows in {pp}"
        p = preds["pred"].to_numpy(dtype=np.float64)
        w, t, h = window[pos], target[pos], holdout[pos]
        order = np.argsort(w, kind="stable")
        w, t, p, h = w[order], t[order], p[order], h[order]
        cuts = np.flatnonzero(np.diff(w)) + 1
        binary = rec.get("metric") == "roc_auc"
        for wi, ti, pi, hi in zip(np.split(w, cuts), np.split(t, cuts), np.split(p, cuts), np.split(h, cuts)):
            if binary:
                y = ti > 0.5
                value, positives = auroc(y, pi), int(y.sum())
                loss = float(np.mean(np.maximum(pi, 0) - pi * y + np.log1p(np.exp(-np.abs(pi)))))  # BCE with logits
            else:
                value, positives = float(np.abs(ti - pi).mean()), -1
                loss = value  # L1, the training loss
            out.append((rec["episode"], rec.get("deploy_window"), rec.get("report_window"), bool(rec.get("carried_over")),
                        int(wi[0]), len(wi), int(hi.sum()), positives, rec.get("metric"), value, loss,
                        first(rec.get("deploy_score")), first(rec.get("reported_score"))))
    f = pd.DataFrame(out, columns=["update", "deploy_window", "report_window", "carried_over", "window", "rows",
                                   "holdout_rows", "positives", "metric", "value", "loss", "rec_deploy", "rec_reported"])
    f.insert(0, "seed", int(seed_dir.name[4:]))
    for i, (k, v) in enumerate((("chain", chain_dir.name), ("db", db), ("task", task), ("mode", mode), ("variant", variant))):
        f.insert(i, k, v)
    return f


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    seed_dirs = sorted(ROOT.glob(f"{PATTERN}/seed{SEEDS}"))
    print(len(seed_dirs), "chains x seeds", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as ex:
        frames = []
        for i, f in enumerate(ex.map(one, seed_dirs)):
            frames.append(f)
            if (i + 1) % 20 == 0:
                print(i + 1, "done", flush=True)
    s = pd.concat(frames, ignore_index=True)
    s["past"] = s.window < s.deploy_window
    s.to_parquet(OUT / "scores.parquet", index=False)
    print("rows:", len(s), "| updates with predictions:", s.groupby(["chain", "seed", "update"]).ngroups,
          "| past:", int(s.past.sum()), "| nan values:", int(s.value.isna().sum()))
    # The records were written from the same predictions, so these must agree.
    for col, name in (("report_window", "rec_reported"), ("deploy_window", "rec_deploy")):
        m = s[(s.window == s[col]) & s[name].notna()]
        d = (m.value - m[name]).abs()
        print(f"check {name}: {len(m)} updates, max |difference| {d.max():.3g}, above 1e-6: {int((d > 1e-6).sum())}")
        print(m.assign(d=d).groupby(["db", "metric"]).d.max().to_string())
    print(s[~s.past].groupby(["db", "variant", "mode"]).agg(rows=("value", "size"), updates=("update", "nunique"),
                                                          max_ahead=("window", lambda x: 0)).drop(columns="max_ahead").to_string())
    ahead = (s.window - s.deploy_window)[~s.past]
    print("windows ahead of the deploy window:", ahead.value_counts().sort_index().to_dict())
