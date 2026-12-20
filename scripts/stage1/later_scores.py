"""R32 results: score the later-window and RelBench test-split predictions of the saved From Scratch(all)
models, then print the decay S(k) at every age and the test-split scores. CPU only; reads
preds_later.parquet / preds_test.parquet written by score_later.py and results/stage1/scores.parquet."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400)
ROOT = Path("logs/rci/x19/out")
# Optional arguments: output directory, database, seed glob. Without them: stage 1 (all but rel-amazon).
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/stage1")
DB = sys.argv[2] if len(sys.argv) > 2 else None
SEEDS = sys.argv[3] if len(sys.argv) > 3 else "[012]"
KEY = ["db", "task", "variant"]


def auroc(y, p):
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def value(binary, t, p):
    return auroc(t > 0.5, p) if binary else float(np.abs(t - p).mean())


def one(seed_dir: Path):
    chain_dir = seed_dir.parent
    rows = pd.read_parquet(chain_dir / "rows.parquet", columns=["__row__", "target", "window"])
    index = pd.Index(rows["__row__"].to_numpy())
    target = rows["target"].to_numpy(dtype=np.float64)
    window = rows["window"].fillna(-1).to_numpy(dtype=np.int64)
    later, test = [], []
    for ep in sorted(seed_dir.glob("ep*")):
        rec = json.loads((ep / "episode.json").read_text())
        binary = rec.get("metric") == "roc_auc"
        pl = ep / "preds_later.parquet"
        if pl.exists():
            preds = pd.read_parquet(pl)
            if len(preds):
                pos = index.get_indexer(preds["__row__"].to_numpy())
                assert (pos >= 0).all(), f"unknown rows in {pl}"
                p = preds["pred"].to_numpy(dtype=np.float64)
                w, t = window[pos], target[pos]
                order = np.argsort(w, kind="stable")
                w, t, p = w[order], t[order], p[order]
                cuts = np.flatnonzero(np.diff(w)) + 1
                for wi, ti, pi in zip(np.split(w, cuts), np.split(t, cuts), np.split(p, cuts)):
                    later.append((chain_dir.name, int(seed_dir.name[4:]), rec["episode"], int(wi[0]), len(wi), value(binary, ti, pi)))
        pt = ep / "preds_test.parquet"
        if pt.exists():
            d = pd.read_parquet(pt)
            test.append((chain_dir.name, int(seed_dir.name[4:]), rec["episode"], rec.get("metric"), len(d),
                         value(binary, d["target"].to_numpy(dtype=np.float64), d["pred"].to_numpy(dtype=np.float64))))
    return later, test


if __name__ == "__main__":
    seed_dirs = [d for d in sorted(ROOT.glob(f"{DB or '*'}__*__scratch_all__x19*/seed{SEEDS}"))
                 if DB or not d.parent.name.startswith("rel-amazon")]
    later, test = [], []
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as ex:
        for a, b in ex.map(one, seed_dirs):
            later += a
            test += b
    L = pd.DataFrame(later, columns=["chain", "seed", "update", "window", "rows", "value"])
    T = pd.DataFrame(test, columns=["chain", "seed", "update", "metric", "rows", "value"])
    L.to_parquet(OUT / "scores_later.parquet", index=False)
    T.to_csv(OUT / "test_scores.csv", index=False)
    print("later-window scores:", len(L), "| chains x seeds with any:", L.groupby(["chain", "seed"]).ngroups,
          "| test scores:", len(T), "| per seed:", T.groupby("seed").size().to_dict(), flush=True)

    S = pd.read_parquet(OUT / "scores.parquet")
    S = S[~S.past & (S["mode"] == "scratch_all")].copy()
    sign = np.where(S.metric == "mae", -1.0, 1.0)
    S["s"] = S.value * sign
    meta = S.drop_duplicates("chain").set_index("chain")[["db", "task", "variant", "metric"]]
    L = L.join(meta, on="chain")
    L["s"] = L.value * np.where(L.metric == "mae", -1.0, 1.0)
    dup = L.merge(S[["chain", "seed", "update", "window", "s"]], on=["chain", "seed", "update", "window"], suffixes=("", "_stored"))
    print("windows scored twice (must be 0):", len(dup))
    A = pd.concat([S[["chain", "seed", "update", "window", "s"]], L[["chain", "seed", "update", "window", "s"]]], ignore_index=True)
    R = S[(S.window == S.report_window) & S.value.notna()].sort_values("update").groupby(["chain", "seed", "window"], as_index=False).tail(1)
    R = R[KEY + ["chain", "seed", "update", "window", "s"]]
    keep = ((R.db != "rel-f1") & (R.variant == "x19")) | ((R.db == "rel-f1") & (R.variant == "x19-di365"))
    R = R[keep]
    out = []
    for k in range(1, int(R["update"].max())):
        stale = A.rename(columns={"s": "s_stale"}).copy()
        stale["update"] += k
        m = R.merge(stale, on=["chain", "seed", "update", "window"])
        m = m[m.s_stale.notna()]
        if not len(m):
            continue
        m["d"] = m.s - m.s_stale
        g = m.groupby(KEY + ["seed"]).agg(S=("d", "mean"), n=("d", "size"), base=("s", "mean")).reset_index()
        g["k"] = k
        out.append(g)
    D = pd.concat(out)
    D["S_pct"] = D.S / D.base.abs() * 100
    D.to_csv(OUT / "decay_from_scratch.csv", index=False)
    Dm = D.groupby(KEY + ["k"]).agg(S_pct=("S_pct", "mean"), n=("n", "mean"), seeds=("seed", "nunique")).reset_index()
    ks = [1, 2, 4, 7, 8, 12, 16, 24, 32, 48, 64]
    print("\n== decay S(k) of From Scratch(all), % of the fresh model's score, mean over seeds ==")
    print(Dm[Dm.k.isin(ks)].pivot(index=["db", "task"], columns="k", values="S_pct").round(2).to_string())
    print("-- windows per seed behind each value --")
    print(Dm[Dm.k.isin(ks)].pivot(index=["db", "task"], columns="k", values="n").round(0).to_string())
    print("-- seeds behind each value --")
    print(Dm[Dm.k.isin(ks)].pivot(index=["db", "task"], columns="k", values="seeds").to_string())
    print("-- mean and median over tasks, and number of tasks --")
    print(Dm[Dm.k.isin(ks)].groupby("k").S_pct.agg(["mean", "median", "count"]).round(2).T.to_string())

    print("\n== RelBench test split, last From Scratch(all) model of each chain ==")
    T = T.join(meta[["db", "task", "variant"]], on="chain")
    last = S.sort_values("update").groupby(["chain", "seed"]).tail(1)[["chain", "seed", "update"]].drop_duplicates(["chain", "seed"])
    print("test scores not from the last update:", len(T.merge(last, on=["chain", "seed"], suffixes=("", "_last")).query("update != update_last")))
    tt = T.groupby(KEY + ["metric"]).agg(test=("value", "mean"), sd=("value", "std"), seeds=("seed", "nunique"), rows=("rows", "first"), update=("update", "first")).reset_index()
    # The same model's score on its own reported window, for comparison.
    rep = S[(S.window == S.report_window)].merge(T[["chain", "seed", "update"]], on=["chain", "seed", "update"])
    rr = rep.groupby(KEY).value.mean().rename("reported_window").reset_index()
    print(tt.merge(rr, on=KEY, how="left").round(4).to_string(index=False))
    sys.exit(0)
