import json, glob
import pandas as pd
U = pd.read_parquet("results/stage1/updates.parquet")
h = lambda d: d.wall_seconds.sum() / 3600
five = [("rel-stack", "user-engagement", "x19"), ("rel-trial", "study-adverse", "x19"), ("rel-f1", "driver-position", "x19-di365"),
        ("rel-hm", "user-churn", "x19"), ("rel-ratebeer", "user-churn", "x19")]
tot = {}
for m in ("scratch_all", "incremental", "replay_p50", "cumulative"):
    tot[m] = {f"{d[4:]}/{t}": round(h(U[(U.db == d) & (U.task == t) & (U.variant == v) & (U["mode"] == m)]), 2) for d, t, v in five}
print("GPU h inside updates on the five ablation tasks, 3 seeds:"); print(pd.DataFrame(tot).to_string()); print(pd.DataFrame(tot).sum().round(1).to_dict())
print("rel-stack scratch_all, 3 seeds, per task:", U[(U.db == "rel-stack") & (U["mode"] == "scratch_all")].groupby("task").wall_seconds.sum().div(3600).round(1).to_dict())
print("rel-f1 at dw per task and mode:", U[(U.db == "rel-f1") & (U.variant == "x19")].groupby(["task", "mode"]).wall_seconds.sum().div(3600).round(1).to_dict())
print("per-update wall s, rel-hm by mode:", U[(U.db == "rel-hm")].groupby("mode").wall_seconds.mean().round(0).to_dict())
rows = []
for ep in sorted(glob.glob("logs/rci/x18/out/rel-amazon*/seed0/ep00*/episode.json")):
    j = json.load(open(ep)); s = j["cost"]["seconds"]; n = j["cost"]["steps"]
    rows.append(dict(name=ep.split("/")[4][12:], ep=j["episode"], new=j["new_rows"], min_steps=j["convergence"]["min_steps"], check=j["check_every"],
                     ms_step=round((s["train_compute"] + s["train_data"]) / n * 1000, 1), val_per_check=round(s["val"] / max(1, j["convergence"]["checks"]), 2),
                     scoring=round(s["scoring"], 0), anytime=round(s["anytime"], 0), setup=round(s["setup"], 0), peak=j.get("peak_rss_gb"), scored_rows=j["scored_rows"]))
print(pd.DataFrame(rows).to_string())
