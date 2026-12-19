"""Stage-1 report numbers (R33). Reads saved outputs only: the flattened update
records, the scores recomputed from stored predictions, the pilot records and the job logs."""
import glob
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 260, "display.max_columns", 80, "display.max_rows", 700)
U = pd.read_parquet("logs/rci/x19/firstlook/updates.parquet")
S = pd.read_parquet("results/stage1/scores.parquet")
ORDER = ["scratch_all", "incremental", "replay_p50", "cumulative"]
KEY = ["db", "task", "variant"]
U["s"] = U.reported_score * np.where(U.metric == "mae", -1.0, 1.0)
S["s"] = S.value * np.where(S.metric == "mae", -1.0, 1.0)
S = S[~S.past]


def rank_set(d):
    return d[((d.db != "rel-f1") & (d.variant == "x19")) | ((d.db == "rel-f1") & (d.variant == "x19-di365"))]


def first(d):
    return next(iter(d.values())) if isinstance(d, dict) and d else None


def head(t):
    print("\n" + "=" * 110 + "\n" + t + "\n" + "=" * 110)


# ---------------------------------------------------------------- 1 completeness
head("1 COMPLETENESS")
C = pd.read_parquet("logs/rci/x19/firstlook/chains.parquet")
print("chains", len(C), "| planned updates", int(C.planned.sum()), "| written", int(C.written.sum()),
      "| incomplete chains", int((C.planned != C.written).sum()))
print("carried over", int(U.carried_over.sum()), "| at 10,000-step cap", int((U.hit_cap == True).sum()),
      "| trained", int((~U.carried_over).sum()))
jobs = []
fails = []
for f in sorted(glob.glob("logs/rci/chains/x19-*.out")):
    txt = open(f, errors="replace").read()
    m = re.search(r"commit (\w+)", txt[:600])
    jid = re.search(r"-(\d+)\.out$", f).group(1)
    cur = None
    for line in txt.splitlines():
        mm = re.match(r"=== (\S+) (\S+) (\S+) seed (\d+) \((\S+)\)", line)
        if mm:
            cur = mm.groups()
            jobs.append([jid, m.group(1) if m else None, *cur, 0])
        elif cur and re.search(r"episode|update|ep\s*\d+", line) and "Warning" not in line:
            jobs[-1][-1] += 1
        if "FAILED" in line or "oom" in line.lower() or "Killed" in line:
            fails.append((jid, line[:160]))
J = pd.DataFrame(jobs, columns=["job", "commit", "db", "task", "mode", "seed", "variant", "lines"])
print("job logs:", J.job.nunique(), "| commits:", J.groupby("commit").job.nunique().to_dict())
act = J[J.lines > 0]
per_chain = act.groupby(["db", "task", "mode", "seed", "variant"]).commit.agg(lambda x: "+".join(sorted(set(x))))
print("chains per commit set (jobs that printed progress lines for the chain):")
print(per_chain.value_counts().to_string())
print("chains with any job:", len(per_chain), "| failure lines:", len(fails))
for x in fails[:12]:
    print("  ", x)
txt = open(sorted(glob.glob("logs/rci/chains/x19-*.out"))[0], errors="replace").read().splitlines()
print("sample log lines:")
for line in [x for x in txt if not x.startswith("/home") and not x.startswith("  ")][:14]:
    print("   ", line[:200])

# ---------------------------------------------------------------- 2 headline
head("2 HEADLINE (C1), 14 tasks, seeds 0-2")
R = S[(S.window == S.report_window) & S.value.notna()].sort_values("update")
R = R.groupby(["chain", "seed", "window"], as_index=False).tail(1)


def v2(g):
    return pd.Series({"score": np.average(g.s, weights=g.rows), "unw": g.s.mean(), "windows": len(g)})


PS = R.groupby(KEY + ["mode", "seed"]).apply(v2, include_groups=False).reset_index()
cost = U.groupby(KEY + ["mode", "seed"]).agg(
    steps=("steps", "sum"), samples=("samples", "sum"), train_h=("s_train", lambda x: x.sum() / 3600),
    val_h=("s_val", lambda x: x.sum() / 3600), scoring_h=("s_scoring", lambda x: x.sum() / 3600),
    anytime_h=("s_anytime", lambda x: x.sum() / 3600), wall_h=("wall", lambda x: x.sum() / 3600)).reset_index()
PS = PS.merge(cost, on=KEY + ["mode", "seed"])
T = PS.groupby(KEY + ["mode"]).agg(score=("score", "mean"), sd=("score", "std"), unw=("unw", "mean"), seeds=("seed", "count"),
                                   windows=("windows", "mean"), steps=("steps", "mean"), samples=("samples", "mean"),
                                   train_h=("train_h", "mean"), val_h=("val_h", "mean"), wall_h=("wall_h", "mean")).reset_index()
T14 = rank_set(T)
piv = lambda col: T14.pivot(index=["db", "task"], columns="mode", values=col).reindex(columns=ORDER)
sc, sd, unw, sm, st = piv("score"), piv("sd"), piv("unw"), piv("samples"), piv("steps")
print("score, mean over seeds (MAE negated):"); print(sc.round(4).to_string())
print("seed SD:"); print(sd.round(4).to_string())
print("windows per task:", T14.pivot(index=["db", "task"], columns="mode", values="windows").scratch_all.to_dict())
gap = sc.sub(sc.scratch_all, axis=0).div(sc.scratch_all.abs(), axis=0) * 100
print("gap to scratch_all, % of |scratch_all|:"); print(gap.round(2).to_string())
for name, x in (("weighted (V2)", sc), ("unweighted", unw)):
    rk = x.rank(axis=1, ascending=False)
    print(f"average rank, {name}:", rk.mean().round(3).to_dict(), "| Friedman p =", round(stats.friedmanchisquare(*[x[m] for m in ORDER]).pvalue, 4))
    ps = {m: stats.wilcoxon(x[m], x.scratch_all).pvalue for m in ORDER[1:]}
    srt = sorted(ps.items(), key=lambda kv: kv[1])
    adj, run = {}, 0.0
    for i, (m, p) in enumerate(srt):
        run = max(run, min(1.0, (len(srt) - i) * p))
        adj[m] = run
    print("   Wilcoxon vs scratch_all, raw:", {m: round(p, 4) for m, p in ps.items()}, "| Holm:", {m: round(p, 4) for m, p in adj.items()})
    print("   wins over scratch_all:", {m: int((x[m] > x.scratch_all).sum()) for m in ORDER[1:]})
print("rank on samples:", sm.rank(axis=1).mean().round(3).to_dict(), "| rank on steps:", st.rank(axis=1).mean().round(3).to_dict())
tot = rank_set(PS).groupby(["mode", "seed"])[["steps", "samples", "train_h", "val_h", "scoring_h", "anytime_h", "wall_h"]].sum().groupby("mode").mean().reindex(ORDER)
print("total cost over the 14 tasks, mean per seed:"); print(tot.round(1).to_string())
print("relative to scratch_all:"); print(tot.div(tot.loc["scratch_all"]).round(3).to_string())
print("per task, samples relative to scratch_all:"); print(sm.div(sm.scratch_all, axis=0).round(3).to_string())

# ---------------------------------------------------------------- 3 Y1
head("3 IS FROM SCRATCH(ALL) TRAINED ENOUGH (Y1)")
rows = []
for ep in sorted(glob.glob("logs/rci/x18/out/*/seed0/ep001/episode.json")):
    j = json.load(open(ep))
    db, task, pmode, var = ep.split("/")[4].split("__")
    c = j["convergence"]
    pat = first(c["patience"])
    met = j["metric"]
    sg = -1.0 if met == "mae" else 1.0
    any_ = [(a["step"], sg * a[met]) for a in j["anytime"] if a.get(met) is not None]
    ab = max(any_, key=lambda t: t[1]) if any_ else (None, np.nan)
    variant = "x19-di365" if "di365" in var else "x19"
    m = U[(U.db == db) & (U.task == task) & (U["mode"] == "scratch_all") & (U.variant == variant)
          & (pd.to_datetime(U.update_time) == pd.Timestamp(j["update_time"]))]
    r = dict(db=db[4:], task=task, var=var[3:], warm=j["warm_started"], p_train=sum(j["train_rows"].values()), p_steps=j["cost"]["steps"],
             p_best=pat["best_step"], p_rep=sg * first(j["reported_score"]) if j["reported_score"] else np.nan,
             p_any_best=ab[1], p_any_step=ab[0], p_rows=j.get("report_rows"), n=len(m))
    if len(m):
        ii = lambda v: "-" if pd.isna(v) else str(int(v))
        ms = m.sort_values("seed")
        r.update(s1_carried=int(m.carried_over.sum()), s1_train=ii(m.train_total.median()), s1_min=ii(m.min_steps.median()),
                 s1_stop="/".join(ii(v) for v in ms.stop_step), s1_best="/".join(ii(v) for v in ms.best_step), s1_rep=m.s.mean(), s1_sd=m.s.std(),
                 s1_rows=ii(m.report_rows.median()), diff_pct=(m.s.mean() - r["p_rep"]) / abs(r["p_rep"]) * 100,
                 diff_any_pct=(m.s.mean() - r["p_any_best"]) / abs(r["p_any_best"]) * 100)
    rows.append(r)
P = pd.DataFrame(rows)
print(P.round(4).to_string())
x = rank_set(U[(U["mode"] == "scratch_all") & ~U.carried_over & U.steps.notna()]).copy()
x["at_min"] = x.stop_step <= x.min_steps + x.check_every
x["passes"] = x.steps * 128 / x.train_total
x["third"] = x.groupby(["chain", "seed"]).episode.transform(lambda e: pd.qcut(e.rank(method="first"), 3, labels=["early", "middle", "late"]))
print("From Scratch(all), per database:")
print(x.groupby("db").agg(updates=("episode", "size"), at_min=("at_min", "mean"), min_steps=("min_steps", "median"), steps=("steps", "median"),
                          best=("best_step", "median"), train_rows=("train_total", "median"), passes=("passes", "median")).round(3).to_string())
print("passes over the training rows (median), by third of the chain:")
print(x.pivot_table(index="db", columns="third", values="passes", aggfunc="median", observed=True).round(2).to_string())

# ---------------------------------------------------------------- 4 stopping
head("4 STOPPING RULE, per database and policy")
x = U[~U.carried_over & U.steps.notna()].copy()
x["at_min"] = x.stop_step <= x.min_steps + x.check_every
fresh = S[S.window == S.report_window][["chain", "db", "task", "mode", "variant", "seed", "update", "window", "s", "carried_over"]]
prev = S[["chain", "seed", "update", "window", "s"]].rename(columns={"s": "s_prev"})
prev["update"] += 1
G = fresh.merge(prev, on=["chain", "seed", "update", "window"])
G = G[~G.carried_over & G.s.notna() & G.s_prev.notna()].copy()
G["prev_better"] = G.s_prev > G.s
G["gain_pct"] = (G.s - G.s_prev) / G.s.abs() * 100
a = x.groupby(["db", "variant", "mode"]).agg(updates=("episode", "size"), min_steps=("min_steps", "median"), steps=("steps", "median"),
                                             selected=("best_step", "median"), at_min=("at_min", "mean"))
b = G.groupby(["db", "variant", "mode"]).agg(compared=("s", "size"), prev_better=("prev_better", "mean"), gain_med=("gain_pct", "median"),
                                             gain_mean=("gain_pct", "mean"))
print(a.join(b).round(3).to_string())

# ---------------------------------------------------------------- 5 seed spread
head("5 SEED SPREAD, 14 tasks")
o = pd.DataFrame(index=sc.index)
o["sd_max"] = sd.max(axis=1)
o["sd_pooled"] = np.sqrt((sd ** 2).mean(axis=1))
srt = np.sort(sc.to_numpy(), axis=1)
o["best"] = sc.idxmax(axis=1)
o["best_minus_second"] = srt[:, -1] - srt[:, -2]
o["best_ft"] = sc[ORDER[1:]].idxmax(axis=1)
o["best_ft_minus_scratch"] = sc[ORDER[1:]].max(axis=1) - sc.scratch_all
o["gap1/sd"] = o.best_minus_second / o.sd_pooled
o["gap2/sd"] = o.best_ft_minus_scratch / o.sd_pooled
print(o.round(4).to_string())

# ---------------------------------------------------------------- 6 along the chain
head("6 ALONG THE CHAIN, 14 tasks")
W = rank_set(R).groupby(["db", "task", "mode", "window"]).agg(s=("s", "mean"), rows=("rows", "mean")).reset_index()
full = W.groupby(["db", "task", "window"])["mode"].nunique()
W = W.merge(full[full == 4].rename("n").reset_index(), on=["db", "task", "window"])
W["third"] = W.groupby(["db", "task", "mode"]).window.transform(lambda w: pd.qcut(w.rank(method="first"), 3, labels=["early", "middle", "late"]))
th = W.groupby(["db", "task", "third", "mode"], observed=True).apply(lambda g: np.average(g.s, weights=g.rows), include_groups=False).unstack("mode").reindex(columns=ORDER)
rk = th.rank(axis=1, ascending=False)
print("average rank per third:"); print(rk.groupby("third", observed=True).mean().round(2).to_string())
g3 = th.sub(th.scratch_all, axis=0).div(th.scratch_all.abs(), axis=0) * 100
print("gap to scratch_all per third, %:"); print(g3.drop(columns="scratch_all").unstack("third").round(2).to_string())

# ---------------------------------------------------------------- 7 decay
head("7 DECAY S(k), k = 1..7 (stored predictions reach 8 windows past the selection window)")
A = S[["chain", "seed", "update", "window", "s"]]
out = []
for k in range(1, 9):
    stale = A.rename(columns={"s": "s_stale"}).copy()
    stale["update"] += k
    m = R.merge(stale, on=["chain", "seed", "update", "window"])
    m = m[m.s_stale.notna()]
    if not len(m):
        continue
    m["d"] = m.s - m.s_stale
    g = m.groupby(KEY + ["mode", "seed"]).agg(S=("d", "mean"), n=("d", "size"), base=("s", "mean")).reset_index()
    g["k"] = k
    out.append(g)
D = pd.concat(out)
D["S_pct"] = D.S / D.base.abs() * 100
Dm = D.groupby(KEY + ["mode", "k"]).agg(S_pct=("S_pct", "mean"), sd=("S_pct", "std"), n=("n", "mean")).reset_index()
D14 = rank_set(Dm)
print("S(k) in % of the fresh model's score, mean over seeds:")
print(D14.pivot(index=["db", "task", "mode"], columns="k", values="S_pct").round(2).to_string())
print("windows per k (mean over tasks):", D14.groupby("k").n.mean().round(1).to_dict())
print("mean over the 14 tasks:"); print(D14.pivot_table(index="mode", columns="k", values="S_pct").reindex(ORDER).round(2).to_string())
print("median over the 14 tasks:"); print(D14.pivot_table(index="mode", columns="k", values="S_pct", aggfunc="median").reindex(ORDER).round(2).to_string())

# ---------------------------------------------------------------- 8 rel-f1
head("8 rel-f1 AT THREE INCREMENT SIZES")
F = T[T.db == "rel-f1"]
for col in ("score", "sd", "samples", "steps", "train_h", "windows"):
    print(col); print(F.pivot(index=["task", "variant"], columns="mode", values=col).reindex(columns=ORDER).round(4).to_string())
fs = F.pivot(index=["task", "variant"], columns="mode", values="score").reindex(columns=ORDER)
print("gap %"); print((fs.sub(fs.scratch_all, axis=0).div(fs.scratch_all.abs(), axis=0) * 100).round(2).to_string())

# ---------------------------------------------------------------- 9 outliers
head("9 OUTLIERS: Finetune below From Scratch(all) by more than one seed SD")
for m in ORDER[1:]:
    pooled = np.sqrt((sd[m] ** 2 + sd.scratch_all ** 2) / 2)
    z = (sc[m] - sc.scratch_all) / pooled
    for idx in z[z < -1].index:
        print(f"  {idx[0]:13s}{idx[1]:18s}{m:12s} gap {gap.loc[idx, m]:+.2f}%  = {z[idx]:+.1f} seed SD")
print("rel-ratebeer incremental (p = 1):"); print(gap.loc["rel-ratebeer"].round(2).to_string())

# ---------------------------------------------------------------- 10 cost
head("10 COST: GPU hours inside updates, all seeds")
h = U.groupby(["db", "mode"]).agg(train=("s_train", "sum"), val=("s_val", "sum"), scoring=("s_scoring", "sum"), anytime=("s_anytime", "sum"),
                                  setup=("s_setup", "sum"), wall=("wall", "sum")) / 3600
print(h.round(1).to_string())
print("by database:"); print(h.groupby("db").sum().round(1).to_string())
print("by policy:"); print(h.groupby("mode").sum().round(1).to_string())
print("total:", h.sum().round(1).to_dict())
tr = U[~U.carried_over & U.steps.notna()]
print("rates per database (rank variants): ms per training step, seconds per update for validation / scoring / anytime")
r = rank_set(tr).groupby("db").agg(ms_step=("s_train", "sum"), steps=("steps", "sum"), val=("s_val", "mean"), scoring=("s_scoring", "mean"),
                                   anytime=("s_anytime", "mean"), wall=("wall", "mean"), updates=("episode", "size"))
r["ms_step"] = r.ms_step / r.steps * 1000
print(r.round(1).to_string())
