"""Stage 1 (X19): tidy tables (R31) and the weight list (R34), from saved outputs only.
Read-only on logs/rci/x19/out. Run after scores.py, which writes scores.parquet."""
import glob
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path("logs/rci/x19/out")
OUT = Path("results/stage1")
OUT.mkdir(parents=True, exist_ok=True)


def first(d):
    return next(iter(d.values())) if isinstance(d, dict) and d else None


def load(path: Path):
    r = json.loads(path.read_text())
    chain = path.parents[2].name
    db, task, mode, variant = chain.split("__")
    seed = int(path.parents[1].name[4:])
    conv = r.get("convergence") or {}
    pat = first(conv.get("patience")) or {}
    extra = conv.get("history_extra") or {}
    metric = r.get("metric")
    met_at = {int(s): v for s, v in extra.get(f"val_{metric}", [])}
    cost = r.get("cost") or {}
    secs = cost.get("seconds") or {}
    tr = r.get("train_rows") or {}
    step0 = r.get("step0") or {}
    min_steps, check, stop, best = conv.get("min_steps"), r.get("check_every"), pat.get("stop_step"), pat.get("best_step")
    if r.get("carried_over"):
        reason = "carried over"
    elif stop is None:
        reason = None
    elif pat.get("hit_cap"):
        reason = "cap"
    elif stop < min_steps + check:  # the first check at or after the minimum
        reason = "minimum"
    else:
        reason = "patience"
    rec = dict(
        chain=chain, db=db, task=task, variant=variant, mode=mode, seed=seed, update=r["episode"], update_time=r.get("update_time"),
        selection_window=r.get("deploy_window"), selection_window_start=r.get("deploy_window_start"), selection_window_rows=r.get("deploy_rows"),
        selection_rows=r.get("selection_rows"), reported_window=r.get("report_window"), reported_window_start=r.get("report_window_start"),
        reported_window_rows=r.get("report_rows"), new_rows=r.get("new_rows"), train_rows_new=tr.get("new"), train_rows_old=tr.get("old"),
        train_rows=sum(v for v in tr.values() if v is not None) if tr else None, min_steps=min_steps, check_every=check,
        steps=cost.get("steps"), selected_step=best, stop_step=stop, stop_reason=reason, checks=conv.get("checks"),
        val_loss_step0=step0.get("val_loss"), val_metric_step0=step0.get(f"val_{metric}"), val_loss_selected=pat.get("best_value"),
        val_metric_selected=met_at.get(best), metric=metric, selection_score=first(r.get("deploy_score")), reported_score=first(r.get("reported_score")),
        samples=cost.get("samples"), seconds_train=(secs.get("train_compute") or 0) + (secs.get("train_data") or 0), seconds_validation=secs.get("val"),
        seconds_scoring=secs.get("scoring"), seconds_anytime=secs.get("anytime"), seconds_setup=secs.get("setup"), wall_seconds=r.get("wall_seconds"),
        peak_rss_gb=r.get("peak_rss_gb"), carried_over=bool(r.get("carried_over")), skipped_windows=r.get("skipped_windows"),
        warm_started=r.get("warm_started"), scored_rows=r.get("scored_rows"), device=cost.get("device"), protocol_hash=r.get("protocol_hash"),
        record_mtime=path.stat().st_mtime)
    curves = [(chain, seed, r["episode"], "validation", int(s), v, met_at.get(int(s)), None) for s, v in conv.get("history") or []]
    curves += [(chain, seed, r["episode"], "anytime", int(a["step"]), None, None, a.get(metric)) for a in r.get("anytime") or []]
    w = path.parent / "model.pt"
    st = w.stat() if w.exists() else None
    weight = (chain, db, task, variant, mode, seed, r["episode"], str(w), st.st_size if st else None, st.st_ino if st else None)
    return rec, curves, weight


paths = sorted(ROOT.glob("*/seed*/ep*/episode.json"))
with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(load, paths))
U = pd.DataFrame([r[0] for r in res])
CU = pd.DataFrame([c for r in res for c in r[1]], columns=["chain", "seed", "update", "kind", "step", "val_loss", "val_metric", "anytime_score"])
W = pd.DataFrame([r[2] for r in res], columns=["chain", "db", "task", "variant", "mode", "seed", "update", "path", "bytes", "inode"])
U.to_parquet(OUT / "updates.parquet", index=False)
CU.to_parquet(OUT / "curves.parquet", index=False)

# chains: plan, written updates, jobs and commits (from the job logs)
jobs = []
for f in sorted(glob.glob("logs/rci/chains/x19-*.out")):
    txt = open(f, errors="replace").read()
    m = re.search(r"commit (\w+)", txt[:600])
    jid = re.search(r"-(\d+)\.out$", f).group(1)
    cur = None
    for line in txt.splitlines():
        mm = re.match(r"=== (\S+) (\S+) (\S+) seed (\d+) \((\S+)\)", line)
        if mm:
            cur = dict(job=jid, commit=m.group(1) if m else None, chain="__".join([mm[1], mm[2], mm[3], mm[5]]), seed=int(mm[4]), ran=None, failed=False)
            jobs.append(cur)
        elif cur is not None and line.startswith('{"chain_key"'):
            cur["ran"] = len(json.loads(line).get("ran_now", []))
        elif cur is not None and "FAILED" in line:
            cur["failed"] = True
J = pd.DataFrame(jobs)
J = J[J.ran.fillna(1) > 0]  # jobs that ran updates of the chain (or ended without a summary)
jj = J.groupby(["chain", "seed"]).agg(commits=("commit", lambda x: "+".join(sorted(set(x)))), job_ids=("job", lambda x: ",".join(sorted(set(x)))),
                                      jobs=("job", "nunique"), failed_jobs=("failed", "sum")).reset_index()
rows = []
for p in sorted(ROOT.glob("*/seed*/chain.json")):
    c = json.loads(p.read_text())
    chain = p.parents[1].name
    db, task, mode, variant = chain.split("__")
    rows.append(dict(chain=chain, db=db, task=task, variant=variant, mode=mode, seed=int(p.parent.name[4:]), updates_expected=c.get("planned_updates"),
                     last_scored_window=c.get("last_scored_window"), protocol_hash=c.get("protocol_hash")))
C = pd.DataFrame(rows).merge(U.groupby(["chain", "seed"]).agg(updates_written=("update", "size"), carried_over=("carried_over", "sum")).reset_index(),
                             on=["chain", "seed"], how="left").merge(jj, on=["chain", "seed"], how="left")
C["status"] = (C.updates_expected == C.updates_written).map({True: "complete", False: "incomplete"})
C["resumed"] = C.jobs > 1
C.to_parquet(OUT / "chains.parquet", index=False)

# R34: which weights the rule keeps
ABL = {("rel-stack", "user-engagement", "x19"), ("rel-trial", "study-adverse", "x19"), ("rel-f1", "driver-position", "x19-di365"),
       ("rel-hm", "user-churn", "x19"), ("rel-ratebeer", "user-churn", "x19")}
g = W.groupby(["chain", "seed"]).update
W["first_or_last"] = (W["update"] == g.transform("min")) | (W["update"] == g.transform("max"))
W["ablation_seed0"] = [(d, t, v) in ABL and s == 0 and m in ("scratch_all", "replay_p50") for d, t, v, s, m in zip(W.db, W.task, W.variant, W.seed, W["mode"])]
W["keep"] = W.first_or_last | W.ablation_seed0
W["inode_kept"] = W.groupby("inode").keep.transform("any")  # carried-over updates are hard links to the previous weights
W.to_csv(OUT / "weights.csv", index=False)
uniq = W.drop_duplicates("inode")
summary = {"files": len(W), "files kept by the rule": int(W.keep.sum()), "files deleted by the rule": int((~W.keep).sum()),
           "GB on disk": round(uniq.bytes.sum() / 1e9, 1), "GB kept": round(uniq[uniq.inode_kept].bytes.sum() / 1e9, 1),
           "GB freed": round(uniq[~uniq.inode_kept].bytes.sum() / 1e9, 1)}
by = W.assign(GB=W.bytes / 1e9).drop_duplicates("inode").groupby(["db", "inode_kept"]).GB.sum().unstack().round(1)

S = pd.read_parquet(OUT / "scores.parquet")
strict = U[~U.carried_over].groupby(["db", "variant", "mode"]).stop_reason.value_counts(normalize=True).unstack().round(3)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
lines = ["# Stage 1 (X19): tidy tables", "", f"Built on RCI from `logs/rci/x19/out` at repository commit {commit}; the build scripts "
         "(`logs/rci/x19/scores.py`, `stage1_tables.py`) are not committed yet.", "",
         "| File | Rows | Bytes | sha256 |", "| --- | --- | --- | --- |"]
for name, n in (("chains.parquet", len(C)), ("updates.parquet", len(U)), ("scores.parquet", len(S)), ("curves.parquet", len(CU)), ("weights.csv", len(W))):
    b = (OUT / name).read_bytes()
    lines.append(f"| {name} | {n} | {len(b)} | {hashlib.sha256(b).hexdigest()} |")
miss = C[C.status != "complete"]
lines += ["", f"Chains: {len(C)}, incomplete: {len(miss)}. Updates: {len(U)}, without a reported score: {int(U.reported_score.isna().sum())}, "
          f"at the step cap: {int((U.stop_reason == 'cap').sum())}, carried over: {int(U.carried_over.sum())}.",
          f"Failed jobs (both resumed): {int(C.failed_jobs.fillna(0).sum())}. Updates without a peak-memory value: {int(U.peak_rss_gb.isna().sum())}.",
          "Per-row predictions: `preds.parquet` next to every update on RCI (19.5 GB in total); not copied.", "",
          "Weights under the R34 rule (nothing is deleted): " + json.dumps(summary)]
(OUT / "MANIFEST.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(by.to_string())
print("stop reason, strict definition:"); print(strict.to_string())
print("peak memory GB by db (max):", U.groupby("db").peak_rss_gb.max().round(1).to_dict())
print("chains resumed:", int(C.resumed.sum()), "| commits:", C.commits.value_counts().to_dict())
