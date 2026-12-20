"""Item 7 of the away plan (frequency study): write the chain lists and queue the jobs. Run on the
RCI login node from the main clone; it reads small json files and calls sbatch.

    python logs/rci/x19/freq_submit.py <db> [<task>] [--seeds 0,1,2] [--only <label>[,<label>]] [dry]

One list per task, seed, interval and budget, with one chain per policy. The interval labels are
m1, m2, m4 (1, 2 and 4 windows) and, on rel-f1, m1, y1, y5 (one window, 1 year, 5 years). A chain is
named <db>__<task>__<policy>__frq-<label>-b<budget>. Every chain starts from the From Scratch(all)
model of stage 1 (same seed) at the chain's own first update and trains a fixed number of steps per
update, without validation. The update grid is counted back from t_val, as in stage 1.

The script can be run again at any time: it queues one 4-hour job for every list that still has an
unfinished chain and no job in the queue. The job gets only the unfinished chains (lists/frqrun/),
because the runner would train a finished chain again once its weights are pruned. The full list
(lists/frq-*.txt) stays as the record of the lane. Ids go to jobs_freq.txt."""
import json
import os
import subprocess
import sys
from pathlib import Path

X = Path("logs/rci/x19")
ROOT, LISTS, INIT = X / "out", X / "lists", X / "init"
AWAY = Path.home() / "git/claude-redelex-away"
TASKS = {"rel-stack": ["user-engagement", "post-votes", "user-badge"],
         "rel-ratebeer": ["beer-churn", "user-churn", "user-count"],
         "rel-f1": ["driver-position", "driver-dnf"]}
MEM = {"rel-stack": "64G", "rel-ratebeer": "80G", "rel-f1": "16G"}
SHORT = {"rel-stack": "stack", "rel-ratebeer": "rb", "rel-f1": "f1"}
POLICIES = ["replay_p50", "incremental", "cumulative"]  # Finetune(p = 0.5), Finetune(p = 1), Finetune(newest share)
BUDGETS = [50, 200, 1000]
FLAGS = "--stop_rule budget --stale_windows 1 --score_after_last 1 --anytime false"


def settings(db: str, dw_days: float):
    """(label, every m-th stage-1 update or None, delta_i in days or None, stage-1 variant, budgets, policies)"""
    if db == "rel-f1":
        return [("m1", 1, None, "x19", [50, 200], ["replay_p50", "cumulative"]),
                ("y1", None, 365, "x19-di365", BUDGETS, POLICIES),
                ("y5", None, 1826, "x19-di1826", BUDGETS, POLICIES)]
    return [(f"m{m}", m, None if m == 1 else m * dw_days, "x19", BUDGETS, POLICIES) for m in (1, 2, 4)]


def finished(seed_dir: Path) -> bool:
    meta = seed_dir / "chain.json"
    if not meta.exists():
        return False
    planned = json.loads(meta.read_text()).get("planned_updates")
    return planned is not None and len(list(seed_dir.glob("ep*/episode.json"))) >= planned


def init_model(db: str, task: str, variant: str, seed: int, every):
    """Weights of the stage-1 From Scratch(all) update at which the chain starts, and that update's time."""
    chain = f"{db}__{task}__scratch_all__{variant}"
    meta = json.loads((ROOT / chain / f"seed{seed}" / "chain.json").read_text())
    planned = meta["planned_updates"]
    first = 1 if every is None else (planned - 1) % every + 1
    rel = Path(chain) / f"seed{seed}" / f"ep{first:03d}" / "model.pt"
    for base in (ROOT, INIT):  # INIT: copies from potato of weights that were pruned on RCI
        if (base / rel).exists() and (base / rel).with_name("episode.json").exists():
            return (base / rel).resolve(), meta["update_times"][first - 1], rel
    return None, meta["update_times"][first - 1], rel


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "dry"]
    dry = "dry" in sys.argv[1:]
    opts = {args[i]: args[i + 1] for i in range(len(args)) if args[i].startswith("--")}
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
    db, tasks = pos[0], pos[1:] or TASKS[pos[0]]
    seeds = [int(s) for s in opts.get("--seeds", "0,1,2").split(",")]
    only = set(opts["--only"].split(",")) if "--only" in opts else None
    queued = set(subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    (LISTS / "frqrun").mkdir(parents=True, exist_ok=True)
    counts, new, missing = {}, [], []
    for task in tasks:
        s1 = json.loads((ROOT / f"{db}__{task}__scratch_all__x19" / "seed0" / "chain.json").read_text())
        dw_days = float(s1["protocol"]["delta_w"].split()[0])
        for label, every, di, s1_variant, budgets, policies in settings(db, dw_days):
            if only and label not in only:
                continue
            for seed in seeds:
                init, t_first, rel = init_model(db, task, s1_variant, seed, every)
                if init is None:
                    missing.append(str(rel))
                for b in budgets:
                    variant = f"frq-{label}-b{b}"
                    name = f"frq-{SHORT[db]}-{task}-{label}-b{b}-s{seed}"
                    lines = [f"{db} {task} {p} {seed} {variant}" for p in policies]
                    todo = [ln for ln, p in zip(lines, policies) if not finished(ROOT / f"{db}__{task}__{p}__{variant}" / f"seed{seed}")]
                    what = ("done" if not todo else "in the queue" if f"x19-FRQ-{name[4:]}" in queued
                            else "no start model" if init is None else "to run")
                    counts[what] = counts.get(what, 0) + 1
                    if what != "to run":
                        continue
                    flags = f"{FLAGS} --max_steps {b} --init_model {init}" + (f" --delta_i_days {di:g}" if di else "")
                    run = LISTS / "frqrun" / f"{name}.txt"
                    cmd = (f"sbatch --parsable -p gpufast -J x19-FRQ-{name[4:]} --mem {MEM[db]} --time 04:00:00 "
                           f"{AWAY}/slurm/rci/run_chain2.sh {run.resolve()} {flags}")
                    print(f"{name}: {len(todo)} chains, first update {t_first[:10]} | {cmd}")
                    if dry:
                        continue
                    (LISTS / f"{name}.txt").write_text("\n".join(lines) + "\n")
                    run.write_text("\n".join(todo) + "\n")
                    env = dict(os.environ, CL_REPO=str(AWAY), CL_OUT=str(ROOT.resolve()))
                    jid = subprocess.run(cmd.split(), capture_output=True, text=True, check=True, env=env).stdout.strip()
                    new.append(f"{jid} {name}")
    print(counts, "| submitted:", len(new))
    if missing:
        print("start models to copy from potato into logs/rci/x19/init/ (with their episode.json):")
        print("\n".join(sorted(set(missing))))
    if new:
        with (X / "jobs_freq.txt").open("a") as fh:
            fh.write("\n".join(new) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
