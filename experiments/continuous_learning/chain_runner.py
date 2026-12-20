r"""Run one chain: one (dataset, task, mode, seed) through every update.

A chain is the unit of the rerun. Seed ``s`` continues its OWN previous model
from update to update (no best-of-k parent), so five seeds are five
independent chains. Each update ``e`` at time ``T_e``:

1. builds the model: fresh (seeded per update) for a cold regime, or this
   chain's previous model for a warm one. A cold regime never loads weights;
2. trains on rows labelled by ``T_e`` (``t <= T_e - Δw``) that are not held
   out, mixed as the regime says (:mod:`.modes`);
3. selects the checkpoint and stops on the next increment, window ``e + 1``
   (loss checked every N optimiser steps, patience P after a minimum number of
   steps). That window is therefore the validation window, and the reported
   score is on the one after it, window ``e + 2``. A window with no rows, or
   with one class only, has no metric: the next window that has one is used
   instead, and the skipped windows are counted. ``selection="holdout"``
   instead stops on held-out entities' rows of the last episode;
4. scores the rows the analysis needs and writes ``preds.parquet``;
5. writes ``episode.json`` last, atomically: the commit marker resume reads.

The first update is the first grid time with ``min_initial_rows`` labelled rows
(the earliest increments are merged into it); after it the step is constant.
The last update is the one at ``last_update`` (default: the dataset's
``val_timestamp``). An update whose increment adds no labelled row trains
nothing: the previous model carries over at no cost.

Layout::

    {out}/{chain_key}/rows.parquet          what every task row is (shared by seeds)
    {out}/{chain_key}/seed{s}/chain.json    config + protocol hash
    {out}/{chain_key}/seed{s}/ep{e:03d}/    model.pt, best_P*.pt, preds*.parquet, episode.json
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import logging
import os
import random
import resource
import shutil
import sys
import time
import warnings
import zlib
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional

import lightning as L
import numpy as np
import pandas as pd
import torch
from relbench.base import Table

from redelex.continual.anchors import ROW_COL, grid_anchor_timestamps, labelled_anchor_range
from redelex.continual.protocol import EpisodePlan, Protocol, grid_update_times
from redelex.continual.regularization import ParameterAnchor, fisher_diagonal
from redelex.continual.replay import ReservoirBuffer
from redelex.continual.shrink_perturb import shrink_perturb_
from redelex.loaders import MixtureLoader, Source, epoch_steps
from redelex.nn.train import (
    AnytimeEvalCallback,
    ConvergenceCallback,
    CostMeterCallback,
    LightningEntityTaskWrapper,
)
from redelex.transforms import AttachTargetTransform

from experiments.continuous_learning.continuous_task import ContinuousWrapper, assert_no_holdout
from experiments.continuous_learning.models import HeterogeneousSAGE
from experiments.continuous_learning.modes import ModeSpec, get_mode
from experiments.continuous_learning.score_chain import (
    make_eval_loader,
    metric_name,
    metric_value,
    needed_rows,
    predict_table,
    rows_frame,
    write_rows_table,
)
from experiments.continuous_learning.utils import get_table_input

# relbench 2.1.1 workarounds (notes/DECISIONS.md): rel-stack's db.zip hash is
# stale upstream, and rel-amazon cannot be rebuilt from raw.
DOWNLOAD = {"rel-amazon": True, "rel-stack": False}

EPISODE_FILE = "episode.json"

# Every update is its own short Trainer run without a Lightning logger: these
# messages would repeat for each one and bury the output that matters.
warnings.filterwarnings("ignore", message=r".*does not have many workers.*")
warnings.filterwarnings("ignore", message=r".*but have no logger configured.*")
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.WARNING)


@dataclass
class ChainConfig:
    dataset: str
    task: str
    mode: str
    seed: int
    out_dir: str
    variant: str = "main"
    # Protocol. None = the task's own window: ΔI = Δw, stride = Δw.
    # delta_i_days = 0 means "never update after the first" (ΔI = ∞).
    delta_i_days: Optional[float] = None
    # Start the update grid at this date (ISO) instead of the first update with
    # enough rows; it becomes the grid's reference, so every ΔI shares it (RQ4).
    first_update: Optional[str] = None
    # Adopt this model at the first update instead of training one (RQ4: every
    # configuration starts from the same model trained up to t0).
    init_model: Optional[str] = None
    anchor_stride_days: Optional[float] = None
    anchor_phase_days: float = 0.0
    # No entity is held out by default: every entity trains.
    holdout_frac: float = 0.0
    # The first update is the first grid time with this many labelled rows: the
    # earliest increments are merged into the first episode. Nothing is merged later.
    min_initial_rows: int = 1000
    # No update runs after this time: "val" = the dataset's val_timestamp, an ISO
    # date, or None for the end of the data. Later windows are still scored on.
    last_update: Optional[str] = "val"
    # Training.
    lr: float = 1e-3
    batch_size: int = 128
    gnn_channels: int = 128
    gnn_layers: int = 2
    num_neighbors: int = 32
    max_steps: int = 10_000
    # Wall-clock cap of one update's fit, in hours (None = no cap).
    max_hours: Optional[float] = 6.0
    # No patience stops an update before min(min_steps, max(min_steps_floor,
    # min_new_passes passes over the newly labelled rows)); min_new_passes = None
    # makes it min_steps for every update.
    min_steps: int = 2_000
    min_steps_floor: int = 200
    min_new_passes: Optional[float] = 10.0
    # Stopping: check every `check_every` steps, or every `check_every_epochs`
    # of an epoch over the training rows (at least `check_min_steps`).
    check_every: Optional[int] = 100
    # With `check_min_div` = d the interval is (minimum steps of the update) / d,
    # between `check_min_steps` and `check_every`; None keeps `check_every` fixed.
    check_min_div: Optional[int] = 20
    check_every_epochs: Optional[float] = None
    check_min_steps: int = 10
    # With `check_dense_until` = s the checks come every `check_min_steps` steps up to
    # step s and every `check_every` steps after it, whatever the size of the increment
    # (the 10,000-step From Scratch(all) reference: on small increments the best
    # step is before step 100, and a check every 10 steps to the end costs too much).
    check_dense_until: Optional[int] = None
    patiences: tuple = (5,)
    monitor: str = "val_loss"
    # "convergence": stop on the selection rows' loss. "budget": train exactly
    # max_steps steps, no validation, keep the final weights (RQ4's steps per update B).
    stop_rule: str = "convergence"
    # Rows a "convergence" update selects its checkpoint on. "next_increment": all
    # rows of window e + 1; the reported score moves to window e + 2 and the last
    # update, which has no window to report on, is not run. "holdout": held-out
    # entities' rows of the last episode; the reported score stays on window e + 1.
    selection: str = "next_increment"
    min_selection_rows: int = 32
    # Selection rows are sampled once per window, the same for every regime and seed.
    selection_max_rows: Optional[int] = 10_000
    # Reporting.
    anytime: bool = True
    anytime_max_rows: int = 25_000
    anytime_schedule: tuple = (0, 10, 25, 50, 100, 250, 500, 1000, 2000)
    # Calibration only: score the next window every `anytime_every` steps instead.
    anytime_every: Optional[int] = None
    # Calibration only: halve the LR after this many checks without improvement
    # of the validation metric (default: constant LR).
    plateau_patience: Optional[int] = None
    stale_windows: Optional[int] = None
    # Frequency study: score this many windows past the chain's last scored one. A fixed-budget
    # chain has no selection window, so its last scored window is the one right after the last
    # update; 1 adds the window a stage-1 chain reports its last update on.
    score_after_last: int = 0
    eval_batch_size: int = 512
    # Keep every patience's best weights (best_P*.pt) after their predictions are
    # written. Off by default: model.pt is all a chain needs to continue or rescore.
    keep_patience_models: bool = False
    # Runtime.
    device: str = "auto"
    torch_threads: Optional[int] = None
    cache_dir: str = ".cache"
    text_embedder: str = "glove"
    max_updates: Optional[int] = None
    deadline: Optional[float] = None
    deadline_margin_s: float = 120.0
    mlflow_uri: Optional[str] = None
    mlflow_experiment: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @property
    def chain_key(self) -> str:
        return f"{self.dataset}__{self.task}__{self.mode}__{self.variant}"

    def chain_root(self) -> Path:
        return Path(self.out_dir) / self.chain_key

    def seed_dir(self) -> Path:
        return self.chain_root() / f"seed{self.seed}"


@dataclass
class ExperimentContext:
    dataset_name: str
    task_name: str
    task: Any
    db: Any
    wrapper: ContinuousWrapper
    data: Any
    col_stats: dict
    plan: EpisodePlan
    protocol: Protocol
    rows: pd.DataFrame
    device: torch.device
    # No update after this time (None: updates run to the end of the data).
    last_update: Optional[pd.Timestamp] = None
    # defined[j]: window j has rows and, for classification, both classes.
    defined: Optional[np.ndarray] = None


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _days(value: Optional[float]) -> Optional[pd.Timedelta]:
    return None if value is None else pd.Timedelta(days=value)


def reports_after_selection(cfg: ChainConfig) -> bool:
    """True when the next increment is used for selection, so the score is reported one later."""
    if cfg.selection not in ("next_increment", "holdout"):
        raise ValueError(f"unknown selection {cfg.selection!r}")
    return cfg.stop_rule != "budget" and cfg.selection == "next_increment"


def defined_windows(rows: pd.DataFrame, num_windows: int, classification: bool) -> np.ndarray:
    """``out[j]``: window ``j`` (1-based) has a metric: rows and, for classification, both classes."""
    window = rows["window"].to_numpy()
    n = np.bincount(window, minlength=num_windows + 1)[: num_windows + 1]
    ok = n > 0
    if classification:
        pos = np.bincount(window, weights=(rows["target"].to_numpy() > 0), minlength=num_windows + 1)[: num_windows + 1]
        ok &= (pos > 0) & (pos < n)
    ok[0] = False
    return ok


def eval_windows(ctx: ExperimentContext, cfg: ChainConfig, ep) -> tuple[Optional[int], Optional[int]]:
    """Windows of an update: (deployed on, reported on), each the next one with a metric.

    The first is the first defined window from ``e + 1``: the selection window
    under next-increment selection, the reported one otherwise. The second is the
    first defined window after it (None unless the next increment is selected on).
    """
    n = ctx.plan.num_windows

    def following(j: int) -> Optional[int]:
        while j <= n and not ctx.defined[j]:
            j += 1
        return j if j <= n else None

    first = following(ep.index + 1)
    if first is None or not reports_after_selection(cfg):
        return first, None
    return first, following(first + 1)


def min_steps_for(cfg: ChainConfig, new_rows: int) -> int:
    """Step before which no patience stops an update that adds ``new_rows`` labelled rows."""
    steps = cfg.min_steps
    if cfg.min_new_passes is not None:
        passes = int(np.ceil(cfg.min_new_passes * new_rows / cfg.batch_size))
        steps = min(cfg.min_steps, max(cfg.min_steps_floor, passes))
    return min(steps, cfg.max_steps)


def first_update_index(wrapper: ContinuousWrapper, times: list, min_rows: int) -> int:
    """First update with at least ``min_rows`` trainable (non-held-out) rows."""
    for i, t in enumerate(times):
        if len(wrapper.trainable(t).df) >= min_rows:
            return i
    raise ValueError(f"no update time has {min_rows} trainable rows")


def build_context(
    cfg: ChainConfig,
    *,
    dataset=None,
    task=None,
    text_embedder=None,
    col_to_stype: Optional[dict] = None,
    graph: bool = True,
) -> ExperimentContext:
    """Load data once: database, task table on the anchor grid, graph, plan.

    ``dataset``, ``task``, ``text_embedder`` and ``col_to_stype`` can be
    injected (tests, notebooks); otherwise they come from relbench and the cache.
    ``graph=False`` stops before the graph is built: the context then has the
    plan and the task rows only, which is all that planning and counting need.
    """
    from redelex.data import make_pkey_fkey_graph

    if dataset is None:
        from relbench.datasets import get_dataset

        dataset = get_dataset(cfg.dataset, download=DOWNLOAD.get(cfg.dataset, False))
    if task is None:
        from relbench.tasks import get_task

        task = get_task(cfg.dataset, cfg.task)
    db = dataset.get_db(upto_test_timestamp=False)
    cache = Path(cfg.cache_dir) / cfg.dataset

    dw = task.timedelta
    stride = _days(cfg.anchor_stride_days) or dw
    phase = pd.Timedelta(days=cfg.anchor_phase_days)
    start, end = labelled_anchor_range(task, db)
    anchors = grid_anchor_timestamps(dataset.val_timestamp, stride, start, end, phase=phase)
    salt = f"{cfg.dataset}/{task.entity_table}/v1"
    anchor_cache = (
        None
        if cfg.extra.get("no_anchor_cache")
        else cache / "anchors" / f"{cfg.task}__s{stride.days}d__p{phase.days}d.parquet"
    )
    wrapper = ContinuousWrapper.from_anchors(
        task, db, anchors, cfg.holdout_frac, salt, cache_path=anchor_cache
    )

    reports_after_selection(cfg)  # validates cfg.selection
    if cfg.selection == "holdout" and cfg.stop_rule != "budget" and not cfg.holdout_frac > 0:
        raise ValueError("selection='holdout' needs holdout_frac > 0")
    native = dw
    if cfg.delta_i_days is None:
        delta_i = native
    elif cfg.delta_i_days == 0:
        delta_i = None  # ΔI = ∞: the first model serves the whole horizon
    else:
        delta_i = pd.Timedelta(days=cfg.delta_i_days)
    reference = pd.Timestamp(cfg.first_update) if cfg.first_update else dataset.val_timestamp
    times = grid_update_times(reference, delta_i or native, first=anchors.min(), last=anchors.max())
    if cfg.first_update:
        times = [t for t in times if t >= reference]
    times = times[first_update_index(wrapper, times, cfg.min_initial_rows):]
    if delta_i is None:
        times = times[:1]
    horizon_end = anchors.max() + pd.Timedelta(days=1)
    plan = EpisodePlan(tuple(times), horizon_end=horizon_end, delta_w=dw)
    if cfg.last_update is None or str(cfg.last_update).lower() == "none":
        last_update = None
    elif cfg.last_update == "val":
        last_update = pd.Timestamp(dataset.val_timestamp)
    else:
        last_update = pd.Timestamp(cfg.last_update)

    protocol = Protocol(
        dataset=cfg.dataset,
        task=cfg.task,
        delta_w=dw,
        delta_i=delta_i,
        anchor_stride=stride,
        anchor_phase=phase,
        holdout_frac=cfg.holdout_frac,
        holdout_salt=salt,
        extra={"min_initial_rows": cfg.min_initial_rows, "first_update": times[0],
               "first_update_requested": cfg.first_update, "selection": cfg.selection,
               "last_update": last_update, "updates": len(times)},
    )

    rows = rows_frame(wrapper.full_table, task, plan)
    defined = defined_windows(rows, plan.num_windows, task.task_type.value == "binary_classification")
    if not graph:
        return ExperimentContext(cfg.dataset, cfg.task, task, db, wrapper, None, {}, plan, protocol, rows,
                                 _device("cpu"), last_update=last_update, defined=defined)
    if col_to_stype is None:
        from experiments.continuous_learning.utils import get_attribute_schema

        col_to_stype = get_attribute_schema(str(cache / "attribute-schema.json"), db)
    if text_embedder is None:
        from experiments.continuous_learning.utils import get_text_embedder

        text_embedder = get_text_embedder(cfg.text_embedder, device=torch.device("cpu"))
    graph_cache = None if cfg.extra.get("no_graph_cache") else str(cache / "materialized")
    data, col_stats = make_pkey_fkey_graph(
        db,
        col_to_stype_dict={t: dict(c) for t, c in col_to_stype.items()},
        text_embedder=text_embedder,
        cache_dir=graph_cache,
    )
    return ExperimentContext(
        cfg.dataset, cfg.task, task, db, wrapper, data, col_stats, plan, protocol, rows, _device(cfg.device),
        last_update=last_update, defined=defined,
    )


def update_seed(seed: int, episode: int) -> int:
    return zlib.crc32(f"{seed}/{episode}".encode()) & 0x7FFFFFFF


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def new_model(ctx: ExperimentContext, cfg: ChainConfig) -> HeterogeneousSAGE:
    return HeterogeneousSAGE(
        data=ctx.data,
        col_stats_dict=ctx.col_stats,
        gnn_channels=cfg.gnn_channels,
        gnn_layers=cfg.gnn_layers,
    )


def training_sources(
    ctx: ExperimentContext, mode: ModeSpec, ep, buffer: Optional[ReservoirBuffer] = None
) -> dict[str, tuple[Table, float]]:
    """The tables an update trains on, with their sample shares."""
    w, T = ctx.wrapper, ep.update_time
    if mode.buffer_size is not None:
        # Bounded replay: the last episode plus the reservoir of earlier rows. The
        # buffer is read back through the held-out filter like every other table.
        held = buffer.row_ids if buffer is not None else []
        return {
            "new": (w.trainable(T, after=ep.new_after), 1.0 - mode.buffer_share),
            "buffer": (w.get_rows(held, part="train"), mode.buffer_share),
        }
    if mode.history == "all":
        if mode.new_share is None:
            return {"all": (w.trainable(T), 1.0)}
        # Older rows are those labelled by the previous update. At the first
        # update there are none, and the mixture gives their share to "new".
        old = w.trainable(ep.prev_update_time) if ep.prev_update_time is not None else w.get_table(T, T, part="train")
        return {
            "new": (w.trainable(T, after=ep.new_after), mode.new_share),
            "old": (old, 1.0 - mode.new_share),
        }
    if mode.history == "last":
        return {"new": (w.trainable(T, after=ep.new_after), 1.0)}
    # last_k: rows newly labelled over the last k updates.
    k = mode.window_episodes
    eps = ctx.plan.episodes
    oldest = ep.index - k  # 1-based index of the update whose cutoff bounds the window
    after = None if oldest < 1 else eps[oldest - 1].labelled_until
    return {"window": (w.trainable(T, after=after), 1.0)}


def _subsample(table: Table, max_rows: Optional[int], key: str) -> Table:
    if max_rows is None or len(table.df) <= max_rows:
        return table
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    keep = np.sort(rng.choice(len(table.df), size=max_rows, replace=False))
    return Table(
        df=table.df.iloc[keep].reset_index(drop=True),
        fkey_col_to_pkey_table=table.fkey_col_to_pkey_table,
        pkey_col=table.pkey_col,
        time_col=table.time_col,
    )


def _window_table(ctx: ExperimentContext, window: Optional[int]) -> Optional[Table]:
    if window is None:
        return None
    return ctx.wrapper.get_table(*ctx.plan.window_bounds(window), part="all")


def selection_table(ctx: ExperimentContext, cfg: ChainConfig, ep, deploy: Table, window: int) -> tuple[Table, str]:
    """Rows an update selects its checkpoint on (see ``ChainConfig.selection``)."""
    w = ctx.wrapper
    if cfg.selection == "next_increment":
        # Keyed by the window: every regime, seed and update that selects on it sees the same rows.
        sel = _subsample(deploy, cfg.selection_max_rows, f"{ctx.dataset_name}/{ctx.task_name}/w{window}/selection")
        return sel, "next_increment"
    # Held-out rows of the whole last episode; wider if that is too small.
    sel = w.trainable(ep.update_time, after=ep.new_after, part="holdout")
    source = "last_episode"
    if len(sel.df) < cfg.min_selection_rows:
        sel = w.trainable(ep.update_time, part="holdout")
        source = "all_labelled_history"
    sel = _subsample(sel, cfg.selection_max_rows, f"{ctx.dataset_name}/{ctx.task_name}/{ep.index}/selection")
    return sel, source


def planned_episodes(ctx: ExperimentContext, cfg: ChainConfig, limit: bool = True) -> list:
    """The updates a chain runs.

    Not those after ``last_update``, and not those without a window to be scored
    on: under next-increment selection an update needs two defined windows after
    it (a plan with a single update keeps it and reports nothing).
    """
    need_report = reports_after_selection(cfg) and ctx.plan.num_updates > 1
    out = []
    for ep in ctx.plan.episodes:
        if ctx.last_update is not None and ep.update_time > ctx.last_update:
            break
        first, report = eval_windows(ctx, cfg, ep)
        if first is None or (need_report and report is None):
            break
        out.append(ep)
    if limit and cfg.max_updates is not None:
        out = out[: cfg.max_updates]
    return out


def last_scored_window(ctx: ExperimentContext, cfg: ChainConfig) -> Optional[int]:
    """Last window any model of the chain is scored on: the last update's reported one.

    None when updates run to the end of the data (every later window is scored).
    """
    if ctx.last_update is None:
        return None
    eps = planned_episodes(ctx, cfg, limit=False)
    if not eps:
        return None
    first, report = eval_windows(ctx, cfg, eps[-1])
    last = report if report is not None else first
    return min(last + cfg.score_after_last, ctx.plan.num_windows)


def _neighbors(cfg: ChainConfig) -> list[int]:
    return [int(cfg.num_neighbors / 2**i) for i in range(cfg.gnn_layers)]


def _check_interval(cfg: ChainConfig, n_train_rows: int, new_rows: Optional[int] = None) -> int:
    """Optimiser steps between validation checks of one update.

    By default the interval follows the update's minimum number of steps
    (:func:`min_steps_for`): one check every ``min_steps / check_min_div`` steps,
    never fewer than ``check_min_steps`` and never more than ``check_every``. Small
    increments, whose best checkpoint comes within the first tens of steps, are
    then checked finely; large ones keep the ``check_every`` interval.
    """
    if cfg.check_dense_until is not None:
        dense, sparse, until = int(cfg.check_min_steps), int(cfg.check_every), int(cfg.check_dense_until)
        if sparse % dense or until % sparse:
            raise ValueError("check_dense_until must be a multiple of check_every, and check_every of check_min_steps")
        return dense
    if cfg.check_every_epochs is not None:
        return epoch_steps(n_train_rows, cfg.batch_size, cfg.check_every_epochs, minimum=cfg.check_min_steps)
    if cfg.check_min_div is None or new_rows is None:
        return int(cfg.check_every)
    scaled = min_steps_for(cfg, new_rows) // int(cfg.check_min_div)
    return int(max(cfg.check_min_steps, min(cfg.check_every, scaled)))


def _validate_at_step0(lightning_model, val_loader, device) -> dict:
    """Validation loss and metric of the weights an update starts from.

    Recorded only: the starting weights are never a candidate at selection, so no
    callback of the training run sees this pass.
    """
    t0 = time.perf_counter()
    probe = L.Trainer(accelerator=device.type, devices=1, logger=False, callbacks=[], enable_checkpointing=False,
                      enable_progress_bar=False, enable_model_summary=False, use_distributed_sampler=False,
                      inference_mode=False)  # metric states are reused by the training run
    logged = probe.validate(lightning_model, val_loader, verbose=False)
    out = {k: float(v) for k, v in (logged[0] if logged else {}).items() if k.startswith("val_")}
    out["seconds"] = time.perf_counter() - t0
    return out


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


class _CoarserChecksAfter(L.Callback):
    """Validate every ``every`` steps once ``after`` steps are done; before that, as the Trainer was set."""

    def __init__(self, after: int, every: int):
        self.after, self.every = int(after), int(every)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Runs before the loop decides on a validation for this step, so step `after` is still checked.
        if trainer.global_step >= self.after:
            trainer.val_check_batch = self.every


class _SeedAudit(L.Callback):
    """Test hook: records the entity id of every training seed."""

    def __init__(self, entity_table: str, sink: list):
        self.entity_table, self.sink = entity_table, sink

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        n = batch[self.entity_table].batch_size
        self.sink.extend(batch[self.entity_table].n_id[:n].tolist())


def run_update(ctx: ExperimentContext, cfg: ChainConfig, mode: ModeSpec, ep, prev_model: Optional[Path], ep_dir: Path) -> dict:
    task, device = ctx.task, ctx.device
    seed = update_seed(cfg.seed, ep.index)
    seed_everything(seed)
    t_setup = time.perf_counter()

    model = new_model(ctx, cfg)
    loaded = False
    adopt = ep.index == 1 and cfg.init_model is not None
    if adopt and (mode.ewc_lambda is not None or mode.buffer_size is not None):
        raise NotImplementedError("init_model is supported for stateless regimes only")
    if adopt:
        model.load_state_dict(torch.load(cfg.init_model, map_location="cpu"))
        loaded = True
    elif mode.warm_start and prev_model is not None:
        fresh = new_model(ctx, cfg) if mode.shrink is not None else None
        model.load_state_dict(torch.load(prev_model, map_location="cpu"))
        loaded = True
        if fresh is not None:
            shrink_perturb_(model, fresh, mode.shrink, mode.perturb)
    elif mode.warm_start and ep.index > 1:
        raise RuntimeError(f"{mode.name} needs the previous model at update {ep.index}")

    # Chain state of the stateful ablations travels next to the previous model.
    state = {}
    if (mode.ewc_lambda is not None or mode.buffer_size is not None) and prev_model is not None:
        state = torch.load(prev_model.parent / "cl_state.pt", map_location="cpu", weights_only=False)
    buffer = anchor = None
    if mode.buffer_size is not None:
        buffer = (ReservoirBuffer.from_state_dict(state["buffer"]) if state.get("buffer")
                  else ReservoirBuffer(mode.buffer_size, seed=update_seed(cfg.seed, 0)))
    if mode.ewc_lambda is not None:
        anchor = (ParameterAnchor.from_state_dict(state["anchor"]) if state.get("anchor")
                  else ParameterAnchor(lam=mode.ewc_lambda, gamma=0.9))

    # An increment that adds no labelled row is not an update: the previous model
    # carries over, whatever the regime, at no training cost.
    new_rows = len(ctx.wrapper.trainable(ep.update_time, after=ep.new_after).df)
    carry = not adopt and new_rows == 0 and prev_model is not None
    if carry:  # the plain previous weights, also for shrink-and-perturb
        model.load_state_dict(torch.load(prev_model, map_location="cpu"))
    sources = {} if adopt or carry else training_sources(ctx, mode, ep, buffer=buffer)
    for name, (table, _) in sources.items():
        assert_no_holdout(table)
    windows = eval_windows(ctx, cfg, ep)
    deploy, report = _window_table(ctx, windows[0]), _window_table(ctx, windows[1])
    if adopt or carry:
        model.to(device)
        if carry:
            _link_or_copy(prev_model, ep_dir / "model.pt")  # the same weights: no second copy on disk
        else:
            torch.save(model.state_dict(), ep_dir / "model.pt")
        record = _score_and_record(ctx, cfg, mode, ep, ep_dir, model, deploy, seed, adopt or carry, sources=sources,
                                   meter=CostMeterCallback(), convergence=None, anytime_cb=None,
                                   selection=None, selection_source=None, check_every=None,
                                   steps_per_epoch=None, anytime_rows=0, setup_s=time.perf_counter() - t_setup,
                                   optimizer=None, anchor=None, buffer=None, loss_fn=None, report=report,
                                   windows=windows, n_new=new_rows)
        if carry:
            record["carried_over"] = True
            if state:
                _link_or_copy(prev_model.parent / "cl_state.pt", ep_dir / "cl_state.pt")
                record["cl_state"] = {"carried_over": True}
        return record
    n_train = sum(len(t.df) for t, _ in sources.values())
    if n_train == 0:
        raise RuntimeError(f"update {ep.index}: no training rows for {mode.name}")
    loader_sources = {}
    for name, (table, share) in sources.items():
        inp = get_table_input(table, task)
        loader_sources[name] = Source(inp.nodes[1], inp.time, inp.target, share)
    steps_per_epoch = epoch_steps(n_train, cfg.batch_size)
    train_loader = MixtureLoader(
        ctx.data,
        task.entity_table,
        loader_sources,
        num_neighbors=_neighbors(cfg),
        batch_size=cfg.batch_size,
        num_samples=steps_per_epoch * cfg.batch_size,
        seed=seed,
        transform_factory=AttachTargetTransform,
    )

    budget = cfg.stop_rule == "budget"
    if cfg.stop_rule not in ("convergence", "budget"):
        raise ValueError(f"unknown stop_rule {cfg.stop_rule!r}")
    selection, selection_source = (None, None) if budget else selection_table(ctx, cfg, ep, deploy, windows[0])
    val_loader = None if budget else make_eval_loader(ctx.data, task, selection, _neighbors(cfg), cfg.eval_batch_size)
    # The anytime curve follows the reported window; never the one selected on.
    anytime_table = _subsample(deploy if report is None else report, cfg.anytime_max_rows,
                               f"{ctx.dataset_name}/{ctx.task_name}/{ep.index}/anytime")

    meter = CostMeterCallback(entity_table=task.entity_table, source_counts=train_loader.source_counts)
    convergence = None if budget else ConvergenceCallback(
        str(ep_dir),
        patiences=tuple(cfg.patiences),
        monitor=cfg.monitor,
        mode="min" if cfg.monitor == "val_loss" or cfg.monitor.endswith("mae") else "max",
        also_record=(f"val_{metric_name(task.task_type)}", "val_loss"),
        min_steps=min_steps_for(cfg, new_rows),
    )
    callbacks = [meter] + ([] if budget else [convergence])
    if not budget and cfg.check_dense_until is not None:
        callbacks.append(_CoarserChecksAfter(cfg.check_dense_until, cfg.check_every))
    anytime_cb = None
    if cfg.anytime and len(anytime_table.df):
        target = anytime_table.df[task.target_col].to_numpy()

        def evaluate(m):
            pred = predict_table(m, ctx.data, task, anytime_table, _neighbors(cfg), cfg.eval_batch_size, device, seed=0)
            return {metric_name(task.task_type): metric_value(task.task_type, target, pred)}

        schedule = tuple(cfg.anytime_schedule)
        if cfg.anytime_every is not None:
            schedule = tuple(range(0, cfg.max_steps + 1, int(cfg.anytime_every)))
        anytime_cb = AnytimeEvalCallback(evaluate, base_schedule=schedule, meter=meter)
        callbacks.append(anytime_cb)

    audit = cfg.extra.get("audit_seen")
    if audit is not None:
        callbacks.append(_SeedAudit(task.entity_table, audit))

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler_cfg = None
    if cfg.plateau_patience is not None:
        higher = task.task_type.value != "regression"
        scheduler_cfg = {"scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, "max" if higher else "min", factor=0.5, patience=int(cfg.plateau_patience))}
    lightning_model = LightningEntityTaskWrapper(
        model=model, optimizer=optimizer, task=task, modes=("val",), lr_scheduler_config=scheduler_cfg
    )
    if anchor is not None and len(anchor):
        lightning_model.cl_penalty = anchor.penalty
    logger = False
    if cfg.mlflow_uri:
        from lightning.pytorch.loggers import MLFlowLogger

        logger = MLFlowLogger(
            experiment_name=cfg.mlflow_experiment or f"cl2_{cfg.variant}",
            run_name=f"{cfg.chain_key}__s{cfg.seed}__e{ep.index:03d}",
            tracking_uri=cfg.mlflow_uri,
        )
        logger.log_hyperparams({"chain_key": cfg.chain_key, "seed": cfg.seed, "episode": ep.index,
                                "update_time": str(ep.update_time), "protocol_hash": ctx.protocol.hash(),
                                "mode": cfg.mode, "variant": cfg.variant})
    check_every = None if budget else _check_interval(cfg, n_train, new_rows)
    val_kwargs = (dict(limit_val_batches=0) if budget
                  else dict(val_check_interval=check_every, check_val_every_n_epoch=None))
    trainer = L.Trainer(
        max_steps=cfg.max_steps,
        max_time=None if cfg.max_hours is None else timedelta(hours=float(cfg.max_hours)),
        **val_kwargs,
        accelerator=device.type,
        devices=1,
        logger=logger,
        callbacks=callbacks,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
    )
    setup_s = time.perf_counter() - t_setup
    step0 = None if budget else _validate_at_step0(lightning_model, val_loader, device)
    trainer.fit(lightning_model, train_loader.loader, val_loader)

    # Continue (and score) from the primary patience's best weights, or from the
    # final weights under a fixed budget.
    if not budget:
        model.load_state_dict(torch.load(ep_dir / "best_model.pt", map_location="cpu"))
    model.to(device)
    torch.save(model.state_dict(), ep_dir / "model.pt")
    return _score_and_record(ctx, cfg, mode, ep, ep_dir, model, deploy, seed, loaded, sources=sources,
                             meter=meter, convergence=convergence, anytime_cb=anytime_cb,
                             selection=selection, selection_source=selection_source, check_every=check_every,
                             steps_per_epoch=steps_per_epoch, anytime_rows=len(anytime_table.df), setup_s=setup_s,
                             optimizer=optimizer, anchor=anchor, buffer=buffer, loss_fn=lightning_model.loss_fn,
                             report=report, windows=windows, n_new=new_rows, step0=step0)


def _score_and_record(ctx, cfg, mode, ep, ep_dir, model, deploy, seed, loaded, *, sources, meter, convergence,
                      anytime_cb, selection, selection_source, check_every, steps_per_epoch, anytime_rows,
                      setup_s, optimizer, anchor, buffer, loss_fn, report=None, windows=(None, None),
                      n_new=None, step0=None) -> dict:
    task, device = ctx.task, ctx.device
    t_score = time.perf_counter()

    # Score windows e + 1 .. hi: at least through this update's reported window, at
    # most through the chain's last scored one; all later windows when neither binds.
    own = windows[1] if windows[1] is not None else windows[0]
    hi = None if cfg.stale_windows is None else max(ep.index + 1 + cfg.stale_windows, own)
    final = last_scored_window(ctx, cfg)
    if final is not None:
        hi = final if hi is None else min(hi, final)
    mask = needed_rows(ctx.rows, ep.index, None if hi is None else hi - (ep.index + 1))
    score_rows = ctx.wrapper.full_table.df[ROW_COL].isin(ctx.rows[ROW_COL][mask])
    to_score = Table(
        df=ctx.wrapper.full_table.df[score_rows.to_numpy()].reset_index(drop=True),
        fkey_col_to_pkey_table=ctx.wrapper.full_table.fkey_col_to_pkey_table,
        pkey_col=ctx.wrapper.full_table.pkey_col,
        time_col=ctx.wrapper.full_table.time_col,
    )
    pred = predict_table(model, ctx.data, task, to_score, _neighbors(cfg), cfg.eval_batch_size, device)
    pd.DataFrame({ROW_COL: to_score.df[ROW_COL].to_numpy(), "pred": pred}).to_parquet(ep_dir / "preds.parquet", index=False)

    # Every other patience: its own next-window predictions (sensitivity of the stopping rule).
    def _score(table, values):
        return metric_value(task.task_type, table.df[task.target_col], values)

    def _concat(tables):
        return Table(df=pd.concat([t.df for t in tables], ignore_index=True),
                     fkey_col_to_pkey_table=deploy.fkey_col_to_pkey_table,
                     pkey_col=deploy.pkey_col, time_col=deploy.time_col)

    both = deploy if report is None else _concat([deploy, report])
    deploy_scores, report_scores = {}, {}
    for p in (convergence.patiences if convergence is not None else ()):
        path = ep_dir / f"best_P{p}.pt"
        if p != convergence.primary and path.exists():
            model.load_state_dict(torch.load(path, map_location="cpu"))
            pp = predict_table(model, ctx.data, task, both, _neighbors(cfg), cfg.eval_batch_size, device)
            pd.DataFrame({ROW_COL: both.df[ROW_COL].to_numpy(), "pred": pp}).to_parquet(
                ep_dir / f"preds_P{p}.parquet", index=False
            )
            deploy_scores[str(p)] = _score(deploy, pp[: len(deploy.df)])
            if report is not None:
                report_scores[str(p)] = _score(report, pp[len(deploy.df):])
    model.load_state_dict(torch.load(ep_dir / "model.pt", map_location="cpu"))
    cl_state = None
    if anchor is not None or buffer is not None:
        new_rows = sources["new"][0]
        if anchor is not None and len(new_rows.df):
            et = task.entity_table
            fisher_loader = make_eval_loader(ctx.data, task, new_rows, _neighbors(cfg), cfg.batch_size)
            fisher = fisher_diagonal(
                model,
                (b.to(device) for b in fisher_loader),
                loss_fn,
                lambda m, b: m(b, et).view(-1)[: b[et].batch_size],
                lambda b: b[et].y.float()[: b[et].batch_size],
                max_batches=64,
            )
            anchor.consolidate(model, fisher)
        if buffer is not None:
            buffer.add(new_rows.df[ROW_COL].to_numpy())
        torch.save({"anchor": anchor.state_dict() if anchor is not None else None,
                    "buffer": buffer.state_dict() if buffer is not None else None}, ep_dir / "cl_state.pt")
        cl_state = {"anchor_params": len(anchor) if anchor is not None else None,
                    "anchor_updates": anchor.episodes if anchor is not None else None,
                    "buffer_rows": len(buffer) if buffer is not None else None,
                    "buffer_seen": buffer.seen if buffer is not None else None}
    deploy_pred = pd.Series(pred, index=to_score.df[ROW_COL].to_numpy())
    primary = str(convergence.primary) if convergence is not None else "final"
    deploy_scores[primary] = _score(deploy, deploy_pred.reindex(deploy.df[ROW_COL]).to_numpy())
    if report is not None:
        report_scores[primary] = _score(report, deploy_pred.reindex(report.df[ROW_COL]).to_numpy())
    meter.add("scoring", time.perf_counter() - t_score)
    meter.add("setup", setup_s)
    (ep_dir / "best_running.pt").unlink(missing_ok=True)
    (ep_dir / "best_model.pt").unlink(missing_ok=True)  # identical to model.pt
    if not cfg.keep_patience_models:
        for path in ep_dir.glob("best_P*.pt"):
            path.unlink()

    return {
        "episode": ep.index,
        "update_time": ep.update_time,
        "deploy_span": list(ctx.plan.window_bounds(windows[0])),
        "deploy_window": windows[0],
        "report_window": windows[1],
        # Start dates of the selection window and of the reported one: with
        # report_rows they let the analysis count each reported window once.
        "deploy_window_start": ctx.plan.window_bounds(windows[0])[0],
        "report_window_start": None if windows[1] is None else ctx.plan.window_bounds(windows[1])[0],
        "report_span": None if windows[1] is None else list(ctx.plan.window_bounds(windows[1])),
        # Windows without a metric that were passed over to reach the two above.
        "skipped_windows": (windows[1] if windows[1] is not None else windows[0]) - ep.index
                           - (2 if windows[1] is not None else 1),
        "new_rows": n_new,
        "carried_over": False,
        "mode": mode.name,
        "seed": cfg.seed,
        "update_seed": seed,
        "warm_started": loaded,
        "trained": bool(sources),
        "stop_rule": cfg.stop_rule,
        "protocol_hash": ctx.protocol.hash(),
        "train_rows": {name: len(t.df) for name, (t, _) in sources.items()},
        "train_shares": {name: share for name, (_, share) in sources.items()},
        "selection_rows": None if selection is None else len(selection.df),
        "selection_entities": None if selection is None else int(selection.df[task.entity_col].nunique()),
        "selection_source": selection_source,
        "deploy_rows": len(deploy.df),
        "report_rows": None if report is None else len(report.df),
        "scored_rows": len(to_score.df),
        "check_every": check_every,
        # Not None: `check_every` holds up to this step, the config's check_every after it.
        "check_dense_until": None if check_every is None else cfg.check_dense_until,
        "step0": step0,
        "final_lr": None if optimizer is None else float(optimizer.param_groups[0]["lr"]),
        "cl_state": cl_state,
        "steps_per_epoch": steps_per_epoch,
        "metric": metric_name(task.task_type),
        # deploy_score: on deploy_window. It is the validation score when that window was
        # selected on; reported_score (on report_window) is then the unbiased one.
        "deploy_score": deploy_scores,
        "reported_score": report_scores if report is not None else None,
        "convergence": None if convergence is None else convergence.summary(),
        "cost": meter.summary(),
        "anytime": anytime_cb.records if anytime_cb is not None else [],
        "anytime_rows": anytime_rows,
    }


def completed_episodes(seed_dir: Path, protocol_hash: str) -> list[int]:
    """Episodes with a committed, protocol-matching ``episode.json``, as a prefix."""
    done = []
    e = 1
    while True:
        path = seed_dir / f"ep{e:03d}" / EPISODE_FILE
        if not path.exists():
            break
        record = json.loads(path.read_text())
        if record.get("protocol_hash") != protocol_hash:
            raise RuntimeError(f"{path} was written under protocol {record.get('protocol_hash')}, not {protocol_hash}")
        if not (path.parent / "model.pt").exists() or not (path.parent / "preds.parquet").exists():
            break
        if record.get("cl_state") and not (path.parent / "cl_state.pt").exists():
            break
        done.append(e)
        e += 1
    return done


def _release_memory() -> float:
    """Free an update's leftovers and return the process's peak resident memory so far, in GB.

    A finished update leaves several GB of trainer and loader objects in reference cycles. Python's
    automatic full collection runs too rarely to keep up, so a long chain grew until the node killed it.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not glibc
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _slurm_deadline() -> Optional[float]:
    value = os.environ.get("SLURM_JOB_END_TIME")
    return float(value) if value else None


def run_chain(cfg: ChainConfig, ctx: Optional[ExperimentContext] = None, **build_kwargs) -> dict:
    """Run (or resume) a chain. Returns a status summary; never trains an episode twice."""
    mode = get_mode(cfg.mode)
    threads_before = torch.get_num_threads()
    if cfg.torch_threads is not None:
        torch.set_num_threads(int(cfg.torch_threads))
    try:
        return _run_chain(cfg, mode, ctx, build_kwargs)
    finally:
        torch.set_num_threads(threads_before)


# Config fields that define a chain's protocol and extent: if they match the
# recorded chain.json, a chain whose every update is committed is complete.
_IDENTITY_FIELDS = ("dataset", "task", "mode", "seed", "variant", "delta_i_days", "anchor_stride_days",
                    "anchor_phase_days", "holdout_frac", "min_initial_rows", "first_update", "max_updates",
                    "selection", "stop_rule", "last_update")


def _already_complete(cfg: ChainConfig) -> Optional[dict]:
    """Recognise a finished chain without loading any data (a resumed job skips it in seconds)."""
    meta_path = cfg.seed_dir() / "chain.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    stored = meta.get("config", {})
    if any(stored.get(f) != getattr(cfg, f) for f in _IDENTITY_FIELDS):
        return None
    if "planned_updates" not in meta:
        return None
    n = meta["planned_updates"] if cfg.max_updates is None else min(meta["planned_updates"], cfg.max_updates)
    try:
        done = completed_episodes(cfg.seed_dir(), meta["protocol_hash"])
    except RuntimeError:
        return None
    if len(done) < n:
        return None
    return {"chain_key": cfg.chain_key, "seed": cfg.seed, "status": "complete", "episodes_total": n,
            "episodes_done": len(done), "ran_now": []}


def _run_chain(cfg: ChainConfig, mode: ModeSpec, ctx: Optional[ExperimentContext], build_kwargs: dict) -> dict:
    if ctx is None:
        finished = _already_complete(cfg)
        if finished is not None:
            return finished
    ctx = ctx or build_context(cfg, **build_kwargs)
    seed_dir = cfg.seed_dir()
    seed_dir.mkdir(parents=True, exist_ok=True)
    rows_path = cfg.chain_root() / "rows.parquet"
    if not rows_path.exists():
        write_rows_table(rows_path, ctx.rows)
    chain_meta = {"config": asdict(cfg), "protocol": ctx.protocol.as_dict(), "protocol_hash": ctx.protocol.hash(),
                  "update_times": [str(t) for t in ctx.plan.update_times], "horizon_end": str(ctx.plan.horizon_end),
                  "planned_updates": len(planned_episodes(ctx, cfg, limit=False)),
                  "last_scored_window": last_scored_window(ctx, cfg)}
    meta_path = seed_dir / "chain.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["protocol_hash"] != chain_meta["protocol_hash"]:
            raise RuntimeError(f"{meta_path}: protocol changed ({old['protocol_hash']} -> {chain_meta['protocol_hash']})")
    _atomic_json(meta_path, chain_meta)

    episodes = planned_episodes(ctx, cfg)
    done = completed_episodes(seed_dir, ctx.protocol.hash())
    deadline = cfg.deadline or _slurm_deadline()
    durations = []
    prev_model = seed_dir / f"ep{done[-1]:03d}" / "model.pt" if done else None
    ran = []
    status = "complete"
    for ep in episodes:
        if ep.index in done:
            continue
        if deadline is not None and durations:
            needed = 1.5 * max(durations) + cfg.deadline_margin_s
            if time.time() + needed > deadline:
                status = "partial"
                break
        ep_dir = seed_dir / f"ep{ep.index:03d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        record = run_update(ctx, cfg, mode, ep, prev_model, ep_dir)
        record["wall_seconds"] = time.time() - start
        record["peak_rss_gb"] = _release_memory()
        _atomic_json(ep_dir / EPISODE_FILE, record)
        durations.append(record["wall_seconds"])
        prev_model = ep_dir / "model.pt"
        ran.append(ep.index)
    return {
        "chain_key": cfg.chain_key,
        "seed": cfg.seed,
        "status": status,
        "episodes_total": len(episodes),
        "episodes_done": len(completed_episodes(seed_dir, ctx.protocol.hash())),
        "ran_now": ran,
    }


def parse_args(argv=None) -> ChainConfig:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    defaults = ChainConfig("", "", "", 0, "")
    for name, value in asdict(defaults).items():
        if name == "extra":
            continue
        flag = f"--{name}"
        if name in ("dataset", "task", "mode", "out_dir"):
            p.add_argument(flag, required=True)
        elif name == "seed":
            p.add_argument(flag, type=int, required=True)
        elif isinstance(value, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=value)
        elif isinstance(value, tuple):
            p.add_argument(flag, type=int, nargs="+", default=list(value))
        elif name in ("mlflow_uri", "mlflow_experiment", "first_update", "init_model", "last_update"):
            p.add_argument(flag, type=lambda s: None if s.lower() == "none" else s, default=value)
        elif value is None:
            p.add_argument(flag, type=lambda s: None if s.lower() == "none" else float(s), default=None)
        else:
            p.add_argument(flag, type=type(value), default=value)
    args = vars(p.parse_args(argv))
    for name in ("patiences", "anytime_schedule"):
        args[name] = tuple(args[name])
    for name in ("check_every", "selection_max_rows", "stale_windows", "max_updates", "torch_threads",
                 "anytime_every", "plateau_patience", "min_steps", "min_steps_floor", "check_dense_until"):
        if args.get(name) is not None:
            args[name] = int(args[name])
    return ChainConfig(**args)


def main(argv=None) -> int:
    cfg = parse_args(argv)
    summary = run_chain(cfg)
    print(json.dumps(summary, default=str))
    return 0 if summary["status"] == "complete" else 3


if __name__ == "__main__":
    sys.exit(main())
