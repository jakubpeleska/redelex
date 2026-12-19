"""First look at stage 1 (X19): flatten every episode.json into one table and print
the per-task scores, ranks and costs. Read-only on logs/rci/x19/out; provisional."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("logs/rci/x19/out")
OUT = Path("logs/rci/x19/firstlook")
OUT.mkdir(parents=True, exist_ok=True)


def first(d, key):
    if not isinstance(d, dict) or not d:
        return None
    return d.get(key, next(iter(d.values())))


def load(path: Path) -> dict:
    r = json.loads(path.read_text())
    chain = path.parents[2].name
    db, task, mode, variant = chain.split("__")
    conv = r.get("convergence") or {}
    prim = str(conv.get("primary")) if conv else "final"
    pat = first(conv.get("patience") or {}, prim) or {}
    cost = r.get("cost") or {}
    secs = cost.get("seconds") or {}
    metric = r.get("metric")
    any_ = [a.get(metric) for a in (r.get("anytime") or []) if a.get(metric) is not None]
    any_steps = [a.get("step") for a in (r.get("anytime") or []) if a.get(metric) is not None]
    step0 = r.get("step0") or {}
    tr = r.get("train_rows") or {}
    return dict(
        chain=chain, db=db, task=task, mode=mode, variant=variant,
        seed=int(path.parents[1].name[4:]), episode=r.get("episode"),
        update_time=r.get("update_time"), mtime=path.stat().st_mtime,
        deploy_window=r.get("deploy_window"), report_window=r.get("report_window"),
        report_rows=r.get("report_rows"), deploy_rows=r.get("deploy_rows"),
        new_rows=r.get("new_rows"), train_new=tr.get("new"), train_total=sum(tr.values()) if tr else None,
        carried_over=bool(r.get("carried_over")), trained=r.get("trained"), warm_started=r.get("warm_started"),
        skipped_windows=r.get("skipped_windows"), check_every=r.get("check_every"),
        min_steps=conv.get("min_steps"), checks=conv.get("checks"),
        stop_step=pat.get("stop_step"), best_step=pat.get("best_step"), hit_cap=pat.get("hit_cap"),
        best_val=pat.get("best_value"), step0_val=step0.get("val_loss"),
        steps=cost.get("steps"), samples=cost.get("samples"),
        s_train=(secs.get("train_compute") or 0) + (secs.get("train_data") or 0),
        s_val=secs.get("val"), s_anytime=secs.get("anytime"), s_scoring=secs.get("scoring"), s_setup=secs.get("setup"),
        device=cost.get("device"), metric=metric, protocol_hash=r.get("protocol_hash"),
        deploy_score=first(r.get("deploy_score"), prim), reported_score=first(r.get("reported_score"), prim),
        any0=any_[0] if any_ else None, any_n=len(any_),
        any_best=(max(any_) if metric == "roc_auc" else min(any_)) if any_ else None,
        any_last=any_[-1] if any_ else None, any_last_step=any_steps[-1] if any_steps else None,
        wall=r.get("wall_seconds"),
    )


paths = sorted(ROOT.glob("*/seed*/ep*/episode.json"))
print(len(paths), "episode.json files", flush=True)
with ThreadPoolExecutor(16) as ex:
    rows = list(ex.map(load, paths))
u = pd.DataFrame(rows)
u.to_parquet(OUT / "updates.parquet", index=False)

chains = []
for p in sorted(ROOT.glob("*/seed*/chain.json")):
    c = json.loads(p.read_text())
    chains.append(dict(chain=p.parents[1].name, seed=int(p.parent.name[4:]), planned=c.get("planned_updates"),
                       last_scored_window=c.get("last_scored_window"), protocol_hash=c.get("protocol_hash")))
c = pd.DataFrame(chains)
got = u.groupby(["chain", "seed"]).agg(written=("episode", "count"), last=("episode", "max")).reset_index()
c = c.merge(got, how="left", on=["chain", "seed"])
c.to_parquet(OUT / "chains.parquet", index=False)

pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400)
print("\n== completeness ==")
print("chains:", len(c), "| incomplete:", int((c.planned != c.written).sum()))
print(c[c.planned != c.written].to_string())
print("updates:", len(u), "| carried over:", int(u.carried_over.sum()), "| hit cap:", int((u.hit_cap == True).sum()),
      "| no reported score:", int(u.reported_score.isna().sum()), "| protocol hashes per chain>1:",
      int((u.groupby("chain").protocol_hash.nunique() > 1).sum()))
print(u.groupby(["db", "variant", "mode"]).agg(chains=("seed", "nunique"), tasks=("task", "nunique"), updates=("episode", "count"),
                                               carried=("carried_over", "sum"), cap=("hit_cap", lambda s: int((s == True).sum())),
                                               device=("device", lambda s: ",".join(sorted({str(x)[:10] for x in s.dropna()})))).to_string())

# V2 score: each reported window once (newest update that reports on it), weighted by labelled rows.
u["s"] = np.where(u.metric == "mae", -u.reported_score, u.reported_score)
v = u.dropna(subset=["reported_score", "report_window"]).sort_values("episode")
w = v.groupby(["db", "task", "variant", "mode", "seed", "report_window"]).tail(1)


def wmean(g):
    return pd.Series(dict(score=np.average(g.s, weights=g.report_rows), score_unw=g.s.mean(), windows=len(g)))


per_seed = w.groupby(["db", "task", "variant", "mode", "seed"]).apply(wmean).reset_index()
costs = u.groupby(["db", "task", "variant", "mode", "seed"]).agg(
    steps=("steps", "sum"), samples=("samples", "sum"), train_h=("s_train", lambda s: s.sum() / 3600),
    val_h=("s_val", lambda s: s.sum() / 3600), other_h=("wall", lambda s: s.sum() / 3600), updates=("episode", "count")).reset_index()
per_seed = per_seed.merge(costs, on=["db", "task", "variant", "mode", "seed"])
per_seed.to_parquet(OUT / "per_seed.parquet", index=False)

t = per_seed.groupby(["db", "task", "variant", "mode"]).agg(
    score=("score", "mean"), sd=("score", "std"), unw=("score_unw", "mean"), seeds=("seed", "count"), windows=("windows", "mean"),
    samples=("samples", "mean"), steps=("steps", "mean"), train_h=("train_h", "mean"), wall_h=("other_h", "mean")).reset_index()
t.to_csv(OUT / "task_policy.csv", index=False)

order = ["scratch_all", "incremental", "replay_p50", "cumulative"]
for variant_sel, title in (("rank", "14 rank tasks (rel-f1 at 1 year)"), ("x19-di1826", "rel-f1 at 5 years"), ("f1dw", "rel-f1 at dw")):
    if variant_sel == "rank":
        tt = t[((t.db != "rel-f1") & (t.variant == "x19")) | ((t.db == "rel-f1") & (t.variant == "x19-di365"))]
    elif variant_sel == "f1dw":
        tt = t[(t.db == "rel-f1") & (t.variant == "x19")]
    else:
        tt = t[t.variant == variant_sel]
    print(f"\n== {title}: score (higher is better; MAE negated), mean over seeds ==")
    sc = tt.pivot(index=["db", "task"], columns="mode", values="score").reindex(columns=order)
    sd = tt.pivot(index=["db", "task"], columns="mode", values="sd").reindex(columns=order)
    print(sc.round(4).to_string())
    print("-- seed SD --")
    print(sd.round(4).to_string())
    print("-- difference to scratch_all in units of scratch_all's |score| (%) --")
    print((sc.sub(sc.scratch_all, axis=0).div(sc.scratch_all.abs(), axis=0) * 100).round(2).to_string())
    print("-- difference to scratch_all in pooled seed SDs --")
    pooled = np.sqrt((sd ** 2).mean(axis=1))
    print(sc.sub(sc.scratch_all, axis=0).div(pooled, axis=0).round(2).to_string())
    print("-- samples relative to scratch_all --")
    sm = tt.pivot(index=["db", "task"], columns="mode", values="samples").reindex(columns=order)
    print(sm.div(sm.scratch_all, axis=0).round(3).to_string())
    print("-- train GPU hours per chain --")
    print(tt.pivot(index=["db", "task"], columns="mode", values="train_h").reindex(columns=order).round(2).to_string())
    if variant_sel == "rank":
        rk = sc.rank(axis=1, ascending=False)
        print("-- average rank on score:", rk.mean().round(2).to_dict(), "| tasks:", len(rk))
        print("-- average rank on samples:", sm.rank(axis=1).mean().round(2).to_dict())
        try:
            from scipy import stats
            print("Friedman:", stats.friedmanchisquare(*[sc[m].to_numpy() for m in order]))
            for m in order[1:]:
                print("Wilcoxon", m, "vs scratch_all:", stats.wilcoxon(sc[m], sc.scratch_all))
        except Exception as e:  # noqa: BLE001
            print("scipy tests failed:", e)

print("\n== stopping, by db and mode (non-carried updates) ==")
x = u[~u.carried_over & u.steps.notna()].copy()
x["at_min"] = x.stop_step <= x.min_steps + x.check_every
x["step0_better"] = np.where(x.metric == "mae", x.any0 < x.reported_score, x.any0 > x.reported_score)
x["regret"] = np.where(x.metric == "mae", (x.reported_score - x.any_best) / x.reported_score.abs(), (x.any_best - x.reported_score) / x.reported_score.abs()) * 100
print(x.groupby(["db", "variant", "mode"]).agg(
    updates=("episode", "count"), min_steps=("min_steps", "median"), stop=("stop_step", "median"), best=("best_step", "median"),
    at_min=("at_min", "mean"), cap=("hit_cap", lambda s: (s == True).mean()), step0_better=("step0_better", "mean"),
    regret_pct=("regret", "median"), train_rows=("train_total", "median")).round(3).to_string())

print("\n== GPU hours spent (all seeds) ==")
h = u.groupby(["db", "mode"]).agg(train=("s_train", "sum"), val=("s_val", "sum"), anytime=("s_anytime", "sum"), scoring=("s_scoring", "sum"),
                                  setup=("s_setup", "sum"), wall=("wall", "sum")) / 3600
print(h.round(1).to_string())
print("total", h.sum().round(1).to_dict())
