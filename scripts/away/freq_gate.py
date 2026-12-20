"""Item 7 (frequency study): the gate "all configurations of a task have the same scored windows and
row counts", and the table behind the cost figure. CPU only; reads score tables and small json files.

    python freq_gate.py <out.csv> <scores.parquet> [<scores.parquet> ...]

The inputs are written by freq_scores.py: the fixed-budget chains, and From Scratch(all) of stage 1
(with --every M for an interval of M windows). A configuration is a chain name plus its "every".
Per task, the timeline runs from the latest first scored date to the earliest last scored date over
all configurations and seeds (a date counts as scored when no prediction is missing). Inside it every configuration and seed must have every date, with
equal row counts and no missing prediction; otherwise the task FAILS and gets no table.
Score: the row-weighted mean over the dates of the timeline (dates without a defined metric are
left out for everyone). Cost: steps, samples and training seconds of the updates that serve a date
of the timeline, plus those of the stage-1 model a fixed-budget chain starts from; "all" also counts
the chain's updates before the timeline."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
ROOT = Path("logs/rci/x19/out")


def cost_of(record: dict) -> np.ndarray:
    c = record.get("cost") or {}
    sec = c.get("seconds") or {}
    return np.array([c.get("steps", 0), c.get("samples", 0), sec.get("train_compute", 0.0) + sec.get("train_data", 0.0)], dtype=float)


def chain_cost(chain: str, seed: int, every: int, used: set) -> dict:
    seed_dir = ROOT / chain / f"seed{seed}"
    meta = json.loads((seed_dir / "chain.json").read_text())
    recs = {}
    for f in seed_dir.glob("ep*/episode.json"):
        r = json.loads(f.read_text())
        if (meta["planned_updates"] - r["episode"]) % every == 0:
            recs[r["episode"]] = r
    start = np.zeros(3)
    init = meta["config"].get("init_model")
    problem = ""
    if init:  # the chain adopted a stage-1 model at its first update: count that model's training
        first = recs[min(recs)]
        src = json.loads(Path(init).with_name("episode.json").read_text())
        start = cost_of(src)
        if src["update_time"] != first["update_time"] or first.get("trained"):
            problem = f"first update {first['update_time']} is not the adopted model's {src['update_time']}"
    inside = sum((cost_of(r) for e, r in recs.items() if e in used), np.zeros(3)) + start
    whole = sum((cost_of(r) for r in recs.values()), np.zeros(3)) + start
    return {"updates": len(used), "steps": inside[0], "samples": inside[1], "train_seconds": inside[2],
            "updates_all": len(recs), "steps_all": whole[0], "problem": problem}


def main() -> int:
    out, files = sys.argv[1], sys.argv[2:]
    F = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    F["config"] = F["chain"] + np.where(F["every"] > 1, " every " + F["every"].astype(str), "")
    tables, failed = [], 0
    for (db, task), g in F.groupby(["db", "task"]):
        span = g[g.missing == 0].groupby(["config", "seed"])["time"].agg(["min", "max"])
        start, end = span["min"].max(), span["max"].min()
        g = g[(g.time >= start) & (g.time <= end)]
        ref = g.groupby("time")["rows"].first()
        problems = []
        if g["updates_done"].lt(g["updates_planned"]).any():
            problems.append("unfinished chains: " + ", ".join(sorted(set(g[g.updates_done < g.updates_planned].config))[:5]))
        for (config, seed), h in g.groupby(["config", "seed"]):
            rows = h.set_index("time")["rows"].sort_index()
            if not rows.index.equals(ref.index):
                problems.append(f"{config} seed {seed}: {len(rows)} dates, not the {len(ref)} of the timeline")
            elif not (rows.to_numpy() == ref.to_numpy()).all():
                problems.append(f"{config} seed {seed}: row counts differ")
            if h["missing"].sum():
                problems.append(f"{config} seed {seed}: {int((h.missing > 0).sum())} dates with missing predictions")
        n_cfg, n_seed = g["config"].nunique(), g["seed"].nunique()
        head = f"{db} {task}: {n_cfg} configurations x {n_seed} seeds, {len(ref)} dates {start.date()} to {end.date()}, {int(ref.sum())} rows"
        rec = []
        for (config, seed), h in g.groupby(["config", "seed"]):
            c = chain_cost(h["chain"].iloc[0], seed, int(h["every"].iloc[0]), set(h["update"]))
            if c["problem"]:
                problems.append(f"{config} seed {seed}: {c.pop('problem')}")
            ok = h[h["value"].notna()]
            rec.append({"db": db, "task": task, "config": config, "mode": h["mode"].iloc[0], "variant": h["variant"].iloc[0],
                        "every": int(h["every"].iloc[0]), "seed": seed, "metric": h["metric"].iloc[0],
                        "score": np.average(ok["value"], weights=ok["rows"]) if len(ok) else np.nan,
                        "dates": len(h), "dates_with_metric": len(ok), "rows": int(h["rows"].sum()), **c})
        if problems:
            failed += 1
            print("FAIL", head)
            print("  " + "\n  ".join(problems[:20]) + (f"\n  ... {len(problems) - 20} more" if len(problems) > 20 else ""))
            continue
        print("PASS", head)
        tables.append(pd.DataFrame(rec))
    if tables:
        T = pd.concat(tables, ignore_index=True)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        T.to_csv(out, index=False)
        S = T.groupby(["db", "task", "config"]).agg(score=("score", "mean"), sd=("score", "std"), seeds=("seed", "nunique"),
                                                    updates=("updates", "mean"), steps=("steps", "mean"),
                                                    train_seconds=("train_seconds", "mean"), steps_all=("steps_all", "mean"))
        print(S.round(4).to_string())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
