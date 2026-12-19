"""CPU only: (a) wins/ties/losses by Jakub's rule, (b) size of the later-window scoring (R32),
(c) whether the last update's reported window already is the RelBench test split."""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400)
ROOT = Path("logs/rci/x19/out")
U = pd.read_parquet("logs/rci/x19/firstlook/updates.parquet")
S = pd.read_parquet("results/stage1/scores.parquet")
S = S[~S.past].copy()
S["s"] = S.value * np.where(S.metric == "mae", -1.0, 1.0)
ORDER = ["scratch_all", "incremental", "replay_p50", "cumulative"]
KEY = ["db", "task", "variant"]

print("=== (a) win if score A > score B + SD of B (seed SD); 14 tasks")
R = S[(S.window == S.report_window) & S.value.notna()].sort_values("update").groupby(["chain", "seed", "window"], as_index=False).tail(1)
PS = R.groupby(KEY + ["mode", "seed"]).apply(lambda g: np.average(g.s, weights=g.rows), include_groups=False).rename("score").reset_index()
T = PS.groupby(KEY + ["mode"]).score.agg(["mean", "std"]).reset_index()
T = T[((T.db != "rel-f1") & (T.variant == "x19")) | ((T.db == "rel-f1") & (T.variant == "x19-di365"))]
m = T.pivot(index=["db", "task"], columns="mode", values="mean")[ORDER]
sd = T.pivot(index=["db", "task"], columns="mode", values="std")[ORDER]
out = pd.DataFrame(index=m.index)
for p in ORDER[1:]:
    out[p] = np.where(m[p] > m.scratch_all + sd.scratch_all, "win", np.where(m.scratch_all > m[p] + sd[p], "loss", "tie"))
print(out.to_string())
print({p: out[p].value_counts().to_dict() for p in ORDER[1:]})
best = m[ORDER[1:]].max(axis=1)
print("any Finetune policy wins:", int((out == "win").any(axis=1).sum()), "of", len(out))

print("\n=== (b) later-window scoring for From Scratch(all)")
rows_out = []
for chain_dir in sorted(ROOT.glob("*__scratch_all__*")):
    db, task, mode, variant = chain_dir.name.split("__")
    rows = pd.read_parquet(chain_dir / "rows.parquet", columns=["window", "time"])
    size = rows[rows.window >= 1].groupby("window").size()
    cj = json.loads((chain_dir / "seed0" / "chain.json").read_text())
    s0 = S[(S.chain == chain_dir.name) & (S.seed == 0)]
    stored = s0.groupby("update").agg(hi=("window", "max"), scored=("rows", "sum"), carried=("carried_over", "first"))
    u = U[(U.chain == chain_dir.name)]
    rate = u.s_scoring.sum() / (S[S.chain == chain_dir.name].rows.sum())  # seconds per scored row, all seeds
    cum = size.sort_index().cumsum()
    total = int(size.sum())
    later = stored.hi.map(lambda h: total - int(cum[cum.index <= h].iloc[-1]) if (cum.index <= h).any() else total)
    trained = ~stored.carried
    rows_out.append(dict(db=db, task=task, variant=variant, updates=len(stored), trained=int(trained.sum()), windows=int(size.index.max()),
                         last_scored=cj.get("last_scored_window"), rows_after_last=int(size[size.index > (cj.get("last_scored_window") or 0)].sum()),
                         stored_rows=int(stored.scored.sum()), later_rows=int(later[trained].sum()), us_per_row=rate * 1e6,
                         gpu_h_3seeds=later[trained].sum() * rate * 3 / 3600, stage1_scoring_h=u.s_scoring.sum() / 3600))
B = pd.DataFrame(rows_out)
print(B.round(2).to_string())
print("total later rows per seed:", int(B.later_rows.sum()), "| estimated GPU hours, 3 seeds:", round(B.gpu_h_3seeds.sum(), 1),
      "| stage-1 scoring hours of these chains:", round(B.stage1_scoring_h.sum(), 1))
print(B.groupby("db")[["later_rows", "gpu_h_3seeds", "stage1_scoring_h"]].sum().round(1).to_string())

print("\n=== (c) is the last update's reported window the RelBench test split?")
cache = Path(os.path.expanduser("~/.cache/relbench"))
for chain_dir in sorted(ROOT.glob("*__scratch_all__*")):
    db, task, mode, variant = chain_dir.name.split("__")
    if variant == "x19-di1826":
        continue
    cand = list(cache.glob(f"{db}/tasks/{task}/test.parquet"))
    rows = pd.read_parquet(chain_dir / "rows.parquet")
    last = S[(S.chain == chain_dir.name) & (S.seed == 0)]
    last = last[last["update"] == last["update"].max()]
    rep = last[last.window == last.report_window]
    rw = int(rep.window.iloc[0]) if len(rep) else None
    mine = rows[rows.window == rw] if rw is not None else rows.iloc[:0]
    msg = f"{db:13s}{task:17s}{variant:10s} last update {int(last['update'].max())} reports on window {rw}: {len(mine)} rows, times {sorted(mine.time.astype(str).unique())[:3]}"
    if cand:
        t = pd.read_parquet(cand[0])
        tcol = [c for c in t.columns if "time" in c.lower() or "date" in c.lower()]
        ts = sorted(pd.to_datetime(t[tcol[0]]).astype(str).unique()) if tcol else []
        same_time = rows[rows.time.astype(str).isin(ts)]
        msg += f" | relbench test: {len(t)} rows at {ts[:2]}, cols {list(t.columns)} | our rows at that time: {len(same_time)} in windows {sorted(same_time.window.unique())[:3]}"
        ecol = [c for c in t.columns if c not in tcol][0]
        if len(same_time):
            a = set(map(tuple, same_time[["entity"]].astype("int64").itertuples(index=False)))
            b = set(map(tuple, t[[ecol]].astype("int64").itertuples(index=False)))
            msg += f" | entities: ours {len(a)}, theirs {len(b)}, common {len(a & b)}"
            tc = [c for c in t.columns if c not in tcol and c != ecol]
            if tc and len(a) == len(b) == len(a & b):
                j = same_time.merge(t, left_on="entity", right_on=ecol)
                msg += f" | targets equal: {bool(np.allclose(j.target.astype(float), j[tc[0]].astype(float)))}"
    else:
        msg += " | no cached relbench test table"
    print(msg)
