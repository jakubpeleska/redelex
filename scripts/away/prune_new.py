"""New runs (stage 3 and the ablations): prune the weights of finished chains on RCI, as the away
plan's "Weights" section says: a chain must be finished and scored, every weight file must be on
potato with an equal sha256, and only files outside the keep rule are deleted.

    python prune_new.py finished                          job names of lanes whose chains are all finished
    python prune_new.py list <tag> <glob> [<glob> ...]    which chains are ready, sha256 of their weights
    python prune_new.py delete <tag> [--yes]              after potato sent its sha256 list

A chain is pruned only when no job of its lane is left in the queue (<tag>_queue.txt, the job names
from squeue): the runner takes a finished chain without its weight files for an unfinished one and
would train it again. For the same reason, never submit a list that names a pruned chain.

    <glob> is relative to logs/rci/x19/out, e.g. "*__x19*/seed[34]".
Files, in logs/rci/x19/prune/: <tag>_dirs.txt (chains to copy), <tag>_weights.csv (every weight file
with its sha256 on RCI and the keep flag), <tag>_sha_potato.txt (from potato, sha256sum format,
paths relative to out/), <tag>_deleted.csv (appended).
The keep rule: the first and the last update of every chain, and every update of seed 0 for
From Scratch(all) and Finetune(p = 0.5) on the five ablation tasks. CPU only."""
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path("logs/rci/x19/out")
WORK = Path("logs/rci/x19/prune")
ABLATION = {("rel-stack", "user-engagement"), ("rel-trial", "study-adverse"), ("rel-f1", "driver-position"),
            ("rel-hm", "user-churn"), ("rel-ratebeer", "user-churn")}
KEEP_ALL_MODES = ("scratch_all", "replay_p50")


LISTS = Path("logs/rci/x19/lists")


def job_name(stem: str) -> str:
    """Slurm job name of a lane, from the name of its list file (as the submit scripts build both)."""
    head, rest = stem.split("-", 1)
    if head == "cl":  # cl-tune-<lane> and cl-final-<lane> run as x19-CL-<lane>
        rest = rest.split("-", 1)[1]
    return f"x19-{head.upper()}-{rest}"


def lanes() -> dict:
    """(db, task, mode, seed, variant) -> job names of the lanes whose list names that chain."""
    out = {}
    for f in LISTS.glob("*.txt"):
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5 and "-" in f.stem:
                out.setdefault(tuple(parts), set()).add(job_name(f.stem))
    return out


def trained(seed_dir: Path) -> bool:
    meta_path = seed_dir / "chain.json"
    if not meta_path.exists():
        return False
    planned = json.loads(meta_path.read_text()).get("planned_updates")
    return planned is not None and len(list(seed_dir.glob("ep*/episode.json"))) >= planned


def do_finished() -> int:
    by_job = {}
    for (db, task, mode, seed, variant), jobs in lanes().items():
        done = trained(ROOT / f"{db}__{task}__{mode}__{variant}" / f"seed{seed}")
        for j in jobs:
            by_job[j] = by_job.get(j, True) and done
    print("\n".join(sorted(j for j, done in by_job.items() if done)))
    return 0


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def keeps_every_update(db: str, task: str, mode: str, variant: str, seed: str) -> bool:
    if seed != "seed0" or mode not in KEEP_ALL_MODES or (db, task) not in ABLATION:
        return False
    return db != "rel-f1" or variant.endswith("di365")  # rel-f1 driver-position counts at 1 year


def ready(seed_dir: Path):
    """(why not, weight files) of one chain; the first is None when the chain can be pruned."""
    db, task, mode, variant = seed_dir.parent.name.split("__")
    meta_path = seed_dir / "chain.json"
    if not meta_path.exists():
        return "no chain.json", []
    meta = json.loads(meta_path.read_text())
    planned = meta.get("planned_updates")
    eps = sorted(seed_dir.glob("ep*"), key=lambda d: int(d.name[2:]))
    records = [d for d in eps if (d / "episode.json").exists()]
    if planned is None or meta["config"].get("max_updates") is not None or len(records) < planned or len(records) != len(eps):
        return f"not finished ({len(records)} of {planned} updates)", []
    # What the analysis needs from the weights: for From Scratch(all), every later window.
    # The 10,000-step reference is scored on its reported window only.
    if mode == "scratch_all" and not variant.startswith("ref10k"):
        for d in eps:
            carried = json.loads((d / "episode.json").read_text()).get("carried_over")
            if not carried and not (d / "preds_later.parquet").exists():
                return "later windows not scored yet", []
    every = keeps_every_update(db, task, mode, variant, seed_dir.name)
    files = []
    for i, d in enumerate(eps):
        f = d / "model.pt"
        if f.exists():
            files.append((str(f.relative_to(ROOT)), every or i in (0, len(eps) - 1)))
    if all(keep for _, keep in files):
        return "nothing to delete", []
    return None, files


def do_list(tag: str, globs: list) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    seed_dirs = sorted({d for g in globs for d in ROOT.glob(g) if d.is_dir()})
    queued = set((WORK / f"{tag}_queue.txt").read_text().split())
    lane_of = lanes()
    why, todo = {}, []
    for d in seed_dirs:
        db, task, mode, variant = d.parent.name.split("__")
        jobs = lane_of.get((db, task, mode, d.name[4:], variant))
        if not jobs:
            reason, files = "no lane found for the chain", []
        elif jobs & queued:
            reason, files = "its lane still has jobs in the queue", []
        else:
            reason, files = ready(d)
        if reason is None:
            todo.append((d, files))
        else:
            why[reason.split(" (")[0]] = why.get(reason.split(" (")[0], 0) + 1
    print(f"{len(seed_dirs)} chains match; ready to prune: {len(todo)}; not ready: {why}")
    paths = [(p, keep) for _, files in todo for p, keep in files]
    with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as ex:
        shas = list(ex.map(sha256, [str(ROOT / p) for p, _ in paths], chunksize=16))
    with (WORK / f"{tag}_weights.csv").open("w", newline="") as fh:
        out = csv.writer(fh, lineterminator="\n")
        out.writerow(["path", "bytes", "keep", "sha256_rci"])
        for (p, keep), s in zip(paths, shas):
            out.writerow([p, (ROOT / p).stat().st_size, int(keep), s])
    (WORK / f"{tag}_dirs.txt").write_text("".join(f"{d.relative_to(ROOT)}\n" for d, _ in todo))
    gb = sum((ROOT / p).stat().st_size for p, keep in paths if not keep) / 1e9
    print(f"weight files: {len(paths)}, to delete after the copy: {sum(not k for _, k in paths)} ({gb:.1f} GB)")
    return 0


def do_delete(tag: str, yes: bool) -> int:
    rows = list(csv.DictReader((WORK / f"{tag}_weights.csv").open()))
    potato = {}
    for line in (WORK / f"{tag}_sha_potato.txt").read_text().splitlines():
        s, name = line.split(None, 1)
        potato[name.strip().removeprefix("./")] = s
    different = [r["path"] for r in rows if potato.get(r["path"]) != r["sha256_rci"]]
    if different:
        print(f"STOP: weights. {len(different)} of {len(rows)} weight files are not on potato with an equal sha256; nothing deleted.")
        print("\n".join(different[:10]))
        return 1
    removed = freed = 0
    with (WORK / f"{tag}_deleted.csv").open("a", newline="") as fh:
        out = csv.writer(fh, lineterminator="\n")
        for r in rows:
            path = ROOT / r["path"]
            if int(r["keep"]) or not path.exists():
                continue
            if path.name != "model.pt" or path.stat().st_size != int(r["bytes"]):
                print("skipped (changed since it was listed):", r["path"])
                continue
            if yes:
                path.unlink()
                out.writerow([r["path"], r["bytes"], r["sha256_rci"], time.strftime("%Y-%m-%d %H:%M:%S")])
            removed += 1
            freed += int(r["bytes"])
    print(f"all {len(rows)} weight files are on potato with an equal sha256; {'removed' if yes else 'would remove'} {removed} files, {freed / 1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "finished":
        sys.exit(do_finished())
    if len(sys.argv) >= 4 and sys.argv[1] == "list":
        sys.exit(do_list(sys.argv[2], sys.argv[3:]))
    if len(sys.argv) >= 3 and sys.argv[1] == "delete":
        sys.exit(do_delete(sys.argv[2], "--yes" in sys.argv[3:]))
    sys.exit(__doc__)
