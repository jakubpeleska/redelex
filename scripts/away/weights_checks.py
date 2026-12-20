"""Weights of stages 1 and 2 (seeds 0-2): the checks of the away plan that must all hold before a
weight file is deleted on RCI. CPU only. Deletes nothing.

    python weights_checks.py [--load]

Reads   logs/rci/x19/mirror_sha_rci.txt, mirror_sha_potato.txt   sha256 of every file under out/, both machines
        logs/rci/x19/results_sha_potato.txt                      sha256 of the tidy tables on potato
        results/stage1/scores.parquet, results/stage2/scores.parquet
Writes  results/stage1/weights_keep.csv, weights_delete.csv, weights_checks.json

The keep rule: the first and the last update of every chain, and every update of seed 0 for
From Scratch(all) and Finetune(p = 0.5) on the five ablation tasks."""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("logs/rci/x19/out")
X19 = Path("logs/rci/x19")
ABLATION = {("rel-stack", "user-engagement", "x19"), ("rel-trial", "study-adverse", "x19"),
            ("rel-f1", "driver-position", "x19-di365"), ("rel-hm", "user-churn", "x19"),
            ("rel-ratebeer", "user-churn", "x19")}
KEEP_ALL_MODES = ("scratch_all", "replay_p50")


def read_sha(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        sha, name = line.split(None, 1)
        out[name.strip().removeprefix("./")] = sha
    return out


def kind(name: str) -> str:
    base = name.rsplit("/", 1)[-1]
    if base == "model.pt":
        return "weights"
    if base.startswith("preds") or base == "rows.parquet":
        return "predictions"
    return "other"


def scoring_of(seed_dir: Path) -> list:
    """Check 1 for one From Scratch(all) chain and seed: one tuple per problem found."""
    window = pd.read_parquet(seed_dir.parent / "rows.parquet", columns=["window"])["window"].fillna(-1).to_numpy()
    eps = sorted(seed_dir.glob("ep*"), key=lambda d: int(d.name[2:]))
    bad, checked = [], 0
    for ep in eps:
        e = int(ep.name[2:])
        rec = json.loads((ep / "episode.json").read_text())
        if not rec.get("carried_over"):
            checked += 1
            later = ep / "preds_later.parquet"
            if not later.exists():
                bad.append((str(ep), "no preds_later.parquet"))
            else:
                have = pq.ParquetFile(ep / "preds.parquet").metadata.num_rows + pq.ParquetFile(later).metadata.num_rows
                want = int((window >= e + 1).sum())
                if have != want:
                    bad.append((str(ep), f"rows {have} != expected {want}"))
        if ep == eps[-1]:
            test = ep / "preds_test.parquet"
            if not test.exists() or pq.ParquetFile(test).metadata.num_rows == 0:
                bad.append((str(ep), "no preds_test.parquet"))
    return [(str(seed_dir), checked, len(eps), bad)]


def loads(path: str):
    import torch

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        return path, isinstance(state, dict) and len(state) > 0, ""
    except Exception as exc:  # noqa: BLE001 - any failure to load fails the check
        return path, False, repr(exc)[:200]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", action="store_true", help="load every kept weight file (check 4)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    ok = {}

    # Check 1: scoring with saved weights is complete, with the expected number of rows.
    seed_dirs = [d for d in sorted(ROOT.glob("*__scratch_all__x19*/seed[012]"))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for rs in ex.map(scoring_of, seed_dirs) for r in rs]
    bad = [b for _, _, _, bs in res for b in bs]
    print(f"[1] saved-weights scoring: {len(res)} From Scratch(all) chains x seeds, {sum(r[1] for r in res)} trained updates, "
          f"{sum(r[2] for r in res)} updates in all, problems: {len(bad)}")
    for b in bad[:20]:
        print("    ", *b)
    by_db = {}
    for d, _, _, bs in res:
        db = Path(d).parent.name.split("__")[0]
        by_db.setdefault(db, [0, 0])
        by_db[db][0] += 1
        by_db[db][1] += len(bs)
    print("    chains x seeds and problems per database:", by_db)
    ok["1_scoring_complete"] = not bad and len(res) > 0

    # Check 2: scores recomputed from the stored predictions equal the recorded ones. Equal means a
    # relative difference of at most 1e-6: the recorded MAE is computed in single precision.
    worst, n_rec, chains2 = 0.0, 0, {}
    for stage in ("stage1", "stage2"):
        s = pd.read_parquet(f"results/{stage}/scores.parquet")
        s = s[s.seed <= 2]
        chains2[stage] = s.groupby(["chain", "seed"]).ngroups
        for col, name in (("report_window", "rec_reported"), ("deploy_window", "rec_deploy")):
            m = s[(s.window == s[col]) & s[name].notna()]
            d = (m.value - m[name]).abs()
            rel = d / m[name].abs().clip(lower=1e-12)
            n_rec += len(m)
            worst = max(worst, float(rel.max()))
            print(f"[2] {stage} {name}: {len(m)} updates, max |recomputed - recorded| {d.max():.3g} absolute, "
                  f"{rel.max():.3g} relative; above 1e-6 relative: {int((rel > 1e-6).sum())}")
    on_disk = len(list(ROOT.glob("*__x19*/seed[012]")))
    print(f"    chains x seeds in the score tables: {chains2}, on disk: {on_disk}")
    ok["2_scores_equal"] = worst <= 1e-6 and sum(chains2.values()) == on_disk

    # Checks 3 and 6: every file of seeds 0-2 is on potato with the same sha256.
    rci, pot = read_sha(X19 / "mirror_sha_rci.txt"), read_sha(X19 / "mirror_sha_potato.txt")
    now = {str(p.relative_to(ROOT)) for p in ROOT.glob("*__x19*/seed[012]/ep*/*")} | {str(p.relative_to(ROOT)) for p in ROOT.glob("*__x19*/rows.parquet")}
    now |= {str(p.relative_to(ROOT)) for p in ROOT.glob("*__x19*/seed[012]/*") if p.is_file()}
    stat = {}
    for name in sorted(now | set(rci)):
        k = kind(name)
        st = stat.setdefault(k, dict(files=0, equal=0, not_hashed=0, missing_on_potato=0, different=0, gone=0))
        st["files"] += 1
        if name not in now:
            st["gone"] += 1
        elif name not in rci:
            st["not_hashed"] += 1
        elif name not in pot:
            st["missing_on_potato"] += 1
        elif rci[name] != pot[name]:
            st["different"] += 1
        else:
            st["equal"] += 1
    for k, st in stat.items():
        print(f"[3/6] {k}: {st}")
    ok["6_weights_on_potato"] = stat["weights"]["equal"] == stat["weights"]["files"] > 0
    ok["3_predictions_on_potato"] = stat["predictions"]["equal"] == stat["predictions"]["files"] > 0
    tables = sorted(p for d in ("results/stage1", "results/stage2") for p in Path(d).glob("*") if p.is_file()
                    and not p.name.startswith("weights_"))
    theirs = read_sha(X19 / "results_sha_potato.txt")
    diff = [str(p) for p in tables if theirs.get(str(p)) != hashlib.sha256(p.read_bytes()).hexdigest()]
    print(f"[3] tidy tables: {len(tables)} files, not equal on potato: {diff}")
    ok["3_tables_on_potato"] = not diff and len(tables) > 0

    # Checks 4 and 5: the keep list and the delete list.
    keep, delete = [], []
    for seed_dir in sorted(ROOT.glob("*__x19*/seed[012]")):
        db, task, mode, variant = seed_dir.parent.name.split("__")
        eps = sorted((d for d in seed_dir.glob("ep*") if (d / "model.pt").exists()), key=lambda d: int(d.name[2:]))
        all_eps = sorted(seed_dir.glob("ep*"), key=lambda d: int(d.name[2:]))
        meta = json.loads((seed_dir / "chain.json").read_text())
        complete = len(all_eps) == len(eps) and len(eps) >= meta.get("planned_updates", 10**9)
        every = (db, task, variant) in ABLATION and mode in KEEP_ALL_MODES and seed_dir.name == "seed0"
        for i, ep in enumerate(eps):
            f = ep / "model.pt"
            st = f.stat()
            name = str(f.relative_to(ROOT))
            row = dict(path=name, bytes=st.st_size, inode=st.st_ino, links=st.st_nlink, sha256_rci=rci.get(name),
                       sha256_potato=pot.get(name), chain_complete=complete)
            if every or i in (0, len(eps) - 1) or not complete:
                keep.append({**row, "why": "seed 0 of an ablation task" if every else "first or last update" if complete else "chain not complete"})
            else:
                delete.append(row)
    K, D = pd.DataFrame(keep), pd.DataFrame(delete)
    incomplete = int((~K.chain_complete).sum())
    kept_inodes = set(K.inode)
    freed = D[~D.inode.isin(kept_inodes)].drop_duplicates("inode").bytes.sum() / 1e9
    unsafe = D[(D.sha256_rci.isna()) | (D.sha256_rci != D.sha256_potato)]
    print(f"[4] keep list: {len(K)} files, {K.drop_duplicates('inode').bytes.sum() / 1e9:.1f} GB; kept because the chain is not complete: {incomplete}")
    print(f"[5] delete list: {len(D)} files, frees {freed:.1f} GB; without an equal copy on potato: {len(unsafe)}")
    print(D.assign(db=D.path.str.split("__").str[0]).groupby("db").agg(files=("path", "size"), gb=("bytes", lambda b: b.sum() / 1e9)).round(1).to_string())
    loaded_ok = None
    if a.load:
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(loads, [str(ROOT / p) for p in K.path], chunksize=8))
        failed = [(p, msg) for p, good, msg in res if not good]
        print(f"[4] kept files loaded: {len(res) - len(failed)} of {len(res)}; failed: {failed[:10]}")
        loaded_ok = not failed
    ok["4_keep_list_loads"] = bool(loaded_ok) and incomplete == 0
    K.to_csv("results/stage1/weights_keep.csv", index=False)
    D.to_csv("results/stage1/weights_delete.csv", index=False)
    ok["5_delete_list_saved"] = len(unsafe) == 0 and len(D) > 0
    print("\nchecks:", json.dumps(ok, indent=1))
    print("ALL CHECKS HOLD" if all(ok.values()) else "NOT ALL CHECKS HOLD: delete nothing")
    Path("results/stage1/weights_checks.json").write_text(json.dumps({"checks": ok, "keep_files": len(K), "delete_files": len(D),
                                                                      "freed_gb": round(float(freed), 1)}, indent=1))
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
