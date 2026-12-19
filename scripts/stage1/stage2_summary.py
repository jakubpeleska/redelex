"""Stage 2 (X19 on rel-amazon): flatten the update records into results/stage2/updates.parquet and
print completeness, scores, wins by Jakub's rule, cost, and the headline over all 18 tasks.
CPU only; read-only on logs/rci/x19/out and results/stage1."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400)
ROOT = Path("logs/rci/x19/out")
OUT = Path("results/stage2")
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["scratch_all", "incremental", "replay_p50", "cumulative"]
NAMES = {"scratch_all": "From Scratch(all)", "incremental": "Finetune(p=1)", "replay_p50": "Finetune(p=0.5)", "cumulative": "Finetune(share)"}
RSS = re.compile(r'"peak_rss_gb":\s*([0-9.]+)')


def first(d, key):
    if not isinstance(d, dict) or not d:
        return None
    return d.get(key, next(iter(d.values())))


def load(path: Path) -> dict:
    text = path.read_text()
    r = json.loads(text)
    chain = path.parents[2].name
    db, task, mode, variant = chain.split("__")
    conv = r.get("convergence") or {}
    prim = str(conv.get("primary")) if conv else "final"
    pat = first(conv.get("patience") or {}, prim) or {}
    cost = r.get("cost") or {}
    secs = cost.get("seconds") or {}
    tr = r.get("train_rows") or {}
    rss = RSS.search(text)
    return dict(
        chain=chain, db=db, task=task, mode=mode, variant=variant, seed=int(path.parents[1].name[4:]),
        update=r.get("episode"), metric=r.get("metric"), report_window=r.get("report_window"), report_rows=r.get("report_rows"),
        train_total=sum(tr.values()) if tr else None, carried_over=bool(r.get("carried_over")),
        check_every=r.get("check_every"), min_steps=conv.get("min_steps"), stop_step=pat.get("stop_step"),
        best_step=pat.get("best_step"), hit_cap=bool(pat.get("hit_cap")), steps=cost.get("steps"), samples=cost.get("samples"),
        s_train=(secs.get("train_compute") or 0) + (secs.get("train_data") or 0), s_val=secs.get("val") or 0,
        s_anytime=secs.get("anytime") or 0, s_scoring=secs.get("scoring") or 0, s_setup=secs.get("setup") or 0,
        wall=r.get("wall_seconds"), peak_rss_gb=float(rss.group(1)) if rss else None,
        reported_score=first(r.get("reported_score"), prim), protocol_hash=r.get("protocol_hash"),
    )


paths = sorted(ROOT.glob("rel-amazon__*/seed*/ep*/episode.json"))
with ThreadPoolExecutor(16) as ex:
    u = pd.DataFrame(list(ex.map(load, paths)))
u.to_parquet(OUT / "updates.parquet", index=False)

print("== completeness ==")
per_chain = u.groupby(["chain", "seed"]).update.count()
print("chains:", len(per_chain), "| with 31 updates:", int((per_chain == 31).sum()), "| updates:", len(u),
      "| carried over:", int(u.carried_over.sum()), "| at cap:", int(u.hit_cap.sum()),
      "| without reported score:", int(u.reported_score.isna().sum()),
      "| protocol hashes per task:", u.groupby("task").protocol_hash.nunique().to_dict(),
      "| peak memory GB max:", round(u.peak_rss_gb.max(), 1))

u["s"] = np.where(u.metric == "mae", -u.reported_score, u.reported_score)
v = u.dropna(subset=["reported_score", "report_window"]).sort_values("update")
w = v.groupby(["db", "task", "mode", "seed", "report_window"]).tail(1)
ps2 = w.groupby(["db", "task", "mode", "seed"]).apply(lambda g: np.average(g.s, weights=g.report_rows), include_groups=False).rename("score").reset_index()
cost2 = u.groupby(["db", "task", "mode", "seed"]).agg(steps=("steps", "sum"), samples=("samples", "sum"), train_h=("s_train", lambda s: s.sum() / 3600)).reset_index()
ps2 = ps2.merge(cost2)
ps2.to_csv(OUT / "per_seed.csv", index=False)


def tables(ps, title):
    t = ps.groupby(["db", "task", "mode"]).score.agg(["mean", "std", "count"]).reset_index()
    m = t.pivot(index=["db", "task"], columns="mode", values="mean")[ORDER]
    sd = t.pivot(index=["db", "task"], columns="mode", values="std")[ORDER]
    print(f"\n== {title}: score (MAE negated), mean over seeds ==")
    print(m.round(4).to_string())
    print("-- seed SD --")
    print(sd.round(4).to_string())
    print("-- difference to From Scratch(all), % of its |score| --")
    print((m.sub(m.scratch_all, axis=0).div(m.scratch_all.abs(), axis=0) * 100).round(2).to_string())
    out = pd.DataFrame(index=m.index)
    for p in ORDER[1:]:
        out[p] = np.where(m[p] > m.scratch_all + sd.scratch_all, "win", np.where(m.scratch_all > m[p] + sd[p], "loss", "tie"))
    print("-- win if A > B + seed SD of B, against From Scratch(all) --")
    print(out.to_string())
    print({p: {k: int((out[p] == k).sum()) for k in ("win", "tie", "loss")} for p in ORDER[1:]})
    print("any Finetune policy wins:", int((out == "win").any(axis=1).sum()), "of", len(out))
    return m, sd


m2, sd2 = tables(ps2, "stage 2, rel-amazon")
c = ps2.groupby(["db", "task", "mode"])[["steps", "samples", "train_h"]].mean().reset_index()
for col in ("samples", "train_h", "steps"):
    p = c.pivot(index=["db", "task"], columns="mode", values=col)[ORDER]
    print(f"-- {col} per chain (mean over seeds), and relative to From Scratch(all) --")
    print(p.round(2).to_string())
    print(p.div(p.scratch_all, axis=0).round(3).to_string())

print("\n== stopping (per policy) ==")
x = u[~u.carried_over].copy()
x["at_min"] = x.stop_step < x.min_steps + x.check_every
x["passes"] = x.samples / x.train_total
print(x.groupby("mode").agg(updates=("update", "count"), min_steps=("min_steps", "median"), stop=("stop_step", "median"),
                            best=("best_step", "median"), at_min=("at_min", "mean"), cap=("hit_cap", "mean"),
                            passes=("passes", "median"), train_rows=("train_total", "median")).reindex(ORDER).round(3).to_string())
print(x.groupby(["task", "mode"]).agg(stop=("stop_step", "median"), at_min=("at_min", "mean"), passes=("passes", "median"),
                                      train_rows=("train_total", "median")).round(3).to_string())

print("\n== along the chain: difference to From Scratch(all) in %, by third of the chain ==")
w2 = w.copy()
w2["third"] = pd.cut(w2["update"], [0, 10, 20, 31], labels=["early", "middle", "late"])
g = w2.groupby(["task", "mode", "third"], observed=True).apply(lambda g: np.average(g.s, weights=g.report_rows), include_groups=False).rename("score").reset_index()
gp = g.pivot(index=["task", "third"], columns="mode", values="score")[ORDER]
print((gp.sub(gp.scratch_all, axis=0).div(gp.scratch_all.abs(), axis=0) * 100).round(2).to_string())

print("\n== GPU hours inside updates (all seeds) ==")
h = u.groupby("mode")[["s_train", "s_val", "s_scoring", "s_anytime", "s_setup", "wall"]].sum() / 3600
print(h.reindex(ORDER).round(1).to_string())
print("total", h.sum().round(1).to_dict())

# Headline over all 18 tasks: the 14 stage-1 tasks from the recomputed scores, plus rel-amazon.
S = pd.read_parquet("results/stage1/scores.parquet")
S = S[~S.past].copy()
S["s"] = S.value * np.where(S.metric == "mae", -1.0, 1.0)
R = S[(S.window == S.report_window) & S.value.notna()].sort_values("update").groupby(["chain", "seed", "window"], as_index=False).tail(1)
ps1 = R.groupby(["db", "task", "variant", "mode", "seed"]).apply(lambda g: np.average(g.s, weights=g.rows), include_groups=False).rename("score").reset_index()
ps1 = ps1[((ps1.db != "rel-f1") & (ps1.variant == "x19")) | ((ps1.db == "rel-f1") & (ps1.variant == "x19-di365"))]
ps = pd.concat([ps1[["db", "task", "mode", "seed", "score"]], ps2[["db", "task", "mode", "seed", "score"]]])
m, sd = tables(ps, "all 18 tasks (rel-f1 at 1 year)")
rk = m.rank(axis=1, ascending=False)
print("average rank:", rk.mean().round(2).to_dict(), "| tasks:", len(rk))
print("Friedman:", stats.friedmanchisquare(*[m[p].to_numpy() for p in ORDER]))
raw = {p: stats.wilcoxon(m[p], m.scratch_all).pvalue for p in ORDER[1:]}
order = sorted(raw, key=raw.get)
holm, prev = {}, 0.0
for i, p in enumerate(order):
    prev = max(prev, min(1.0, raw[p] * (len(order) - i)))
    holm[p] = prev
print("Wilcoxon against From Scratch(all), raw:", {k: round(v, 4) for k, v in raw.items()}, "| Holm:", {k: round(v, 4) for k, v in holm.items()})
