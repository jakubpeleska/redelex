"""Stage 3: queue the later-window scoring of finished From Scratch(all) chains (seeds 3-4), as the
away plan's "Weights" section asks before any of their weight files is pruned. Run on the RCI login
node from the main clone; it only reads small json files and calls sbatch.

    python logs/rci/x19/submit_later.py [dry]

One job per chain and seed (rel-ratebeer beer-churn: four shards), with the memory and time of the
stage-1 scoring. A chain is skipped while it trains, when every trained update already has
preds_later.parquet, or when a job of the same name is in the queue. Ids go to later/jobs3.txt."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("logs/rci/x19/out")
LATER = Path("logs/rci/x19/later")
SHORT = {"rel-amazon": "amazon", "rel-hm": "hm", "rel-stack": "stack", "rel-ratebeer": "rb", "rel-f1": "f1", "rel-trial": "trial"}
# partition, memory, time limit: as in the stage-1 scoring
SLURM = {"rel-amazon": ("gpufast", "150G", "04:00:00"), "rel-hm": ("gpu", "100G", "08:00:00"),
         "rel-stack": ("gpu", "80G", "12:00:00"), "rel-ratebeer": ("gpu", "100G", "12:00:00"),
         "rel-f1": ("gpu", "16G", "08:00:00"), "rel-trial": ("gpu", "32G", "01:00:00")}


def state(seed_dir: Path) -> str:
    meta_path = seed_dir / "chain.json"
    if not meta_path.exists():
        return "training"
    planned = json.loads(meta_path.read_text()).get("planned_updates")
    eps = sorted(seed_dir.glob("ep*"), key=lambda d: int(d.name[2:]))
    if planned is None or len(eps) < planned or not all((d / "episode.json").exists() and (d / "model.pt").exists() for d in eps):
        return "training"
    for d in eps:
        if not json.loads((d / "episode.json").read_text()).get("carried_over") and not (d / "preds_later.parquet").exists():
            return "to score"
    return "scored" if (eps[-1] / "preds_test.parquet").exists() else "to score"


def main() -> int:
    dry = "dry" in sys.argv[1:]
    queued = set(subprocess.run(["squeue", "-u", subprocess.getoutput("whoami"), "-h", "-o", "%j"], capture_output=True, text=True).stdout.split())
    counts, new = {}, []
    for seed_dir in sorted(ROOT.glob("*__scratch_all__x19*/seed[34]")):
        db, task, _, variant = seed_dir.parent.name.split("__")
        seed = seed_dir.name[4:]
        st = state(seed_dir)
        shards = 4 if (db, task) == ("rel-ratebeer", "beer-churn") else 1
        for shard in range(shards):
            name = f"lat3-{SHORT[db]}-{task}{variant[3:]}-s{seed}" + (f"-{shard}" if shards > 1 else "")
            what = st if st != "to score" or name not in queued else "in the queue"
            counts[what] = counts.get(what, 0) + 1
            if what != "to score":
                continue
            lst = LATER / f"{name}.txt"
            part, mem, limit = SLURM[db]
            cmd = ["sbatch", "--parsable", "--nice=100", "-p", part, "--mem", mem, "--time", limit, "-J", name,
                   "logs/rci/x19/score_later.sh", str(lst)]
            print(" ".join(cmd))
            if dry:
                continue
            lst.write_text(f"{seed_dir.parent.name} {seed} {shard} {shards}\n")
            jid = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
            new.append(f"{jid} {name}")
            if db == "rel-amazon":  # 4-hour partition: a second job takes over if the first one runs out of time
                cmd2 = cmd[:3] + ["-d", f"afterany:{jid}"] + cmd[3:]
                new.append(subprocess.run(cmd2, capture_output=True, text=True, check=True).stdout.strip() + f" {name} (resume)")
    print(counts, "| submitted:", len(new))
    if new:
        with (LATER / "jobs3.txt").open("a") as fh:
            fh.write("\n".join(new) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
