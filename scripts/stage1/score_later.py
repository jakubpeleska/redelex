"""Score the saved models of a finished chain on what the run left out (R32):
every later window beyond the stored ones (preds_later.parquet) and, for the last
update, the RelBench test split (preds_test.parquet). Written next to preds.parquet;
no existing file is changed. Resumable: finished updates are skipped."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch
from relbench.base import Table

from experiments.continuous_learning.chain_runner import (ChainConfig, _neighbors, _slurm_deadline, build_context,
                                                          new_model)
from experiments.continuous_learning.score_chain import predict_table
from redelex.continual.anchors import ROW_COL


def atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--chain_dir", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--check", action="store_true", help="re-score the first update's stored rows and compare")
    p.add_argument("--torch_threads", type=int, default=None)
    a = p.parse_args()

    chain_dir = Path(a.chain_dir)
    seed_dir = chain_dir / f"seed{a.seed}"
    ep_dirs = sorted(seed_dir.glob("ep*"), key=lambda d: int(d.name[2:]))
    last_index = int(ep_dirs[-1].name[2:])
    todo = []
    for ep_dir in ep_dirs:
        e = int(ep_dir.name[2:])
        if e % a.shards != a.shard:
            continue
        rec = json.loads((ep_dir / "episode.json").read_text())
        later = not rec.get("carried_over") and not (ep_dir / "preds_later.parquet").exists()
        test = e == last_index and not (ep_dir / "preds_test.parquet").exists()
        if later or test:
            todo.append((e, ep_dir, later, test))
    name = f"{chain_dir.name} seed {a.seed} shard {a.shard}/{a.shards}"
    if not todo and not a.check:
        print(json.dumps({"chain": name, "status": "complete", "scored_now": 0}))
        return 0

    meta = json.loads((seed_dir / "chain.json").read_text())
    known = {f.name for f in dataclasses.fields(ChainConfig)}
    c = {k: v for k, v in meta["config"].items() if k in known}
    for k in ("patiences", "anytime_schedule"):
        c[k] = tuple(c[k])
    c["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ChainConfig(**c)
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    ctx = build_context(cfg)
    if ctx.protocol.hash() != meta["protocol_hash"]:
        raise RuntimeError(f"protocol changed: {ctx.protocol.hash()} != {meta['protocol_hash']}")
    rows, full = ctx.rows, ctx.wrapper.full_table
    saved = pd.read_parquet(chain_dir / "rows.parquet", columns=[ROW_COL, "window"])
    row_id = rows[ROW_COL].to_numpy()
    window = rows["window"].to_numpy()
    if not (len(saved) == len(rows) and (saved[ROW_COL].to_numpy() == row_id).all() and (saved["window"].to_numpy() == window).all()
            and (full.df[ROW_COL].to_numpy() == row_id).all()):
        raise RuntimeError("task rows differ from the chain's rows.parquet")
    device, task = ctx.device, ctx.task
    model = new_model(ctx, cfg)

    def table_of(mask: np.ndarray) -> Table:
        return Table(df=full.df[mask].reset_index(drop=True), fkey_col_to_pkey_table=full.fkey_col_to_pkey_table,
                     pkey_col=full.pkey_col, time_col=full.time_col)

    def predict(table: Table) -> np.ndarray:
        return predict_table(model, ctx.data, task, table, _neighbors(cfg), cfg.eval_batch_size, device)

    if a.check:
        ep_dir = ep_dirs[0]
        have = pd.read_parquet(ep_dir / "preds.parquet")
        model.load_state_dict(torch.load(ep_dir / "model.pt", map_location="cpu"))
        model.to(device)
        t = table_of(np.isin(row_id, have[ROW_COL].to_numpy()))
        again = predict(t)
        same_order = bool((t.df[ROW_COL].to_numpy() == have[ROW_COL].to_numpy()).all())
        diff = np.abs(again - have["pred"].to_numpy()) if same_order else np.array([np.nan])
        print(json.dumps({"check": ep_dir.name, "rows": len(t.df), "same_order": same_order, "max_abs_diff": float(diff.max()),
                          "mean_abs_diff": float(diff.mean()), "pred_sd": float(have["pred"].std())}), flush=True)

    deadline, durations, scored = _slurm_deadline(), [], []
    for e, ep_dir, later, test in todo:
        if deadline is not None and durations and time.time() + 1.5 * max(durations) + 120 > deadline:
            print(json.dumps({"chain": name, "status": "partial", "scored_now": scored}))
            return 3
        t0 = time.time()
        model.load_state_dict(torch.load(ep_dir / "model.pt", map_location="cpu"))
        model.to(device)
        n_later = n_test = 0
        if later:
            have = pd.read_parquet(ep_dir / "preds.parquet", columns=[ROW_COL])[ROW_COL].to_numpy()
            mask = (window >= e + 1) & ~np.isin(row_id, have)
            t = table_of(mask)
            pred = predict(t) if len(t.df) else np.zeros(0, dtype=np.float32)
            atomic_parquet(pd.DataFrame({ROW_COL: t.df[ROW_COL].to_numpy(), "pred": pred}), ep_dir / "preds_later.parquet")
            n_later = len(t.df)
        if test:
            t = task.get_table("test", mask_input_cols=False)
            pred = predict(t)
            atomic_parquet(pd.DataFrame({"entity": t.df[task.entity_col].to_numpy(), "time": pd.to_datetime(t.df[t.time_col]).to_numpy(),
                                         "target": t.df[task.target_col].to_numpy(), "pred": pred}), ep_dir / "preds_test.parquet")
            n_test = len(t.df)
        durations.append(time.time() - t0)
        scored.append(e)
        print(json.dumps({"update": e, "later_rows": n_later, "test_rows": n_test, "seconds": round(durations[-1], 1)}), flush=True)
    print(json.dumps({"chain": name, "status": "complete", "scored_now": scored}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
