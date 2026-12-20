import json

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.continuous_learning.chain_runner import (
    ChainConfig,
    build_context,
    completed_episodes,
    defined_windows,
    eval_windows,
    last_scored_window,
    min_steps_for,
    _check_interval,
    parse_args,
    planned_episodes,
    run_chain,
    training_sources,
)
from experiments.continuous_learning.score_chain import metric_value
from experiments.continuous_learning.modes import ABLATION_ROSTER, MAIN_ROSTER, get_mode
from redelex.nn.train import ConvergenceCallback
from redelex.continual.anchors import HOLDOUT_COL, ROW_COL

from .conftest import STREAM_COL_TO_STYPE
from .helpers import FakeTextEmbedder, StreamChurnTask, StreamCountTask, StreamDataset

SMALL = dict(
    gnn_channels=8,
    num_neighbors=4,
    batch_size=64,
    max_steps=40,
    check_every=10,
    patiences=(2, 3),
    anytime_schedule=(0, 10, 25),
    min_initial_rows=128,
    holdout_frac=0.2,
    selection="holdout",
    min_steps=0,
    last_update=None,
    device="cpu",
    max_updates=3,
)


def _cfg(tmp_path, mode="cumulative", seed=0, task="churn", **kw):
    params = {**SMALL, **kw}
    return ChainConfig(
        dataset="stream", task=task, mode=mode, seed=seed, out_dir=str(tmp_path),
        extra={"no_anchor_cache": True, "no_graph_cache": True, **params.pop("extra", {})}, **params,
    )


_CTX = {}


def _ctx(cfg, task_cls=StreamChurnTask):
    key = (task_cls.__name__, cfg.holdout_frac, cfg.min_initial_rows, cfg.delta_i_days, cfg.selection,
           cfg.last_update)
    if key not in _CTX:
        ds = StreamDataset()
        _CTX[key] = build_context(
            cfg, dataset=ds, task=task_cls(ds), text_embedder=FakeTextEmbedder(), col_to_stype=STREAM_COL_TO_STYPE
        )
    return _CTX[key]


def _episodes(cfg):
    out = []
    for e in completed_episodes(cfg.seed_dir(), json.loads((cfg.seed_dir() / "chain.json").read_text())["protocol_hash"]):
        out.append(json.loads((cfg.seed_dir() / f"ep{e:03d}" / "episode.json").read_text()))
    return out


def test_plan_has_several_updates_and_a_label_delay():
    cfg = _cfg("/unused")
    ctx = _ctx(cfg)
    eps = ctx.plan.episodes

    assert len(eps) >= 4
    for ep in eps:
        train = ctx.wrapper.trainable(ep.update_time).df
        assert train[ctx.task.time_col].max() <= ep.update_time - ctx.task.timedelta
        lo, hi = ep.deploy_span
        assert not train[ctx.task.time_col].between(lo, hi, inclusive="left").any()


# The other shares and window lengths take the code path of replay_p50 and scratch_k2, and the
# tuning variants of the CL ablation that of ewc and shrink_perturb.
_SAME_PATH = {"replay_p25", "replay_p75", "scratch_k4", "scratch_k8", "ewc_l10", "ewc_l1000",
              "shrink_perturb_s20", "shrink_perturb_s80", "shrink_perturb_p001", "shrink_perturb_p50"}


@pytest.mark.parametrize("mode", [m.name for m in MAIN_ROSTER + ABLATION_ROSTER if m.name not in _SAME_PATH])
def test_every_mode_runs_three_updates(tmp_path, mode):
    cfg = _cfg(tmp_path, mode=mode)
    seen = []
    cfg.extra["audit_seen"] = seen
    summary = run_chain(cfg, ctx=_ctx(cfg))

    assert summary["status"] == "complete" and summary["episodes_done"] == 3
    eps = _episodes(cfg)
    spec = get_mode(mode)
    assert [e["warm_started"] for e in eps] == [False] + [spec.warm_start] * 2
    for e in eps:
        d = cfg.seed_dir() / f"ep{e['episode']:03d}"
        assert (d / "model.pt").exists() and (d / "preds_P3.parquet").exists()
        # Only model.pt survives: the other weight files are duplicates or already scored.
        expected = {"model.pt"} | ({"cl_state.pt"} if e["cl_state"] is not None else set())
        assert {f.name for f in d.glob("*.pt")} == expected
        assert e["selection_rows"] > 0 and e["cost"]["steps"] > 0
        assert isinstance(e["new_rows"], int) and e["new_rows"] > 0
        assert e["anytime"][0]["step"] == 0
        assert set(e["deploy_score"]) == {"2", "3"}

    # No held-out entity is ever a training seed.
    ctx = _ctx(cfg)
    held = set(ctx.wrapper.full_table.df.loc[ctx.wrapper.full_table.df[HOLDOUT_COL], ctx.task.entity_col])
    assert seen and held and held.isdisjoint(seen)


def test_sources_match_each_regime():
    cfg = _cfg("/unused")
    ctx = _ctx(cfg)
    ep = ctx.plan.episodes[2]
    t = ctx.task.time_col

    def rows(mode):
        return {k: (v[0].df, v[1]) for k, v in training_sources(ctx, get_mode(mode), ep).items()}

    all_rows = rows("cumulative")["all"][0]
    new = rows("incremental")["new"][0]
    mix = rows("replay_p50")
    assert new[t].min() > ep.new_after and new[t].max() <= ep.labelled_until
    assert len(mix["new"][0]) + len(mix["old"][0]) == len(all_rows)
    assert mix["new"][1] == mix["old"][1] == 0.5
    assert rows("scratch_last")["new"][0].equals(new)
    k2 = rows("scratch_k2")["window"][0]
    assert len(new) < len(k2) < len(all_rows)


def test_resume_equals_an_uninterrupted_chain(tmp_path):
    # Single-threaded: multi-threaded CPU kernels are not bitwise reproducible.
    full = _cfg(tmp_path / "full", mode="replay_p50", torch_threads=1)
    run_chain(full, ctx=_ctx(full))

    part = _cfg(tmp_path / "part", mode="replay_p50", max_updates=2, torch_threads=1)
    run_chain(part, ctx=_ctx(part))
    part.max_updates = 3
    again = run_chain(part, ctx=_ctx(part))

    assert again["ran_now"] == [3]
    a = pd.read_parquet(full.seed_dir() / "ep003" / "preds.parquet")
    b = pd.read_parquet(part.seed_dir() / "ep003" / "preds.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_preds_cover_next_window_and_past_holdout(tmp_path):
    cfg = _cfg(tmp_path, mode="incremental")
    ctx = _ctx(cfg)
    run_chain(cfg, ctx=ctx)
    rows = pd.read_parquet(cfg.chain_root() / "rows.parquet")
    preds = pd.read_parquet(cfg.seed_dir() / "ep002" / "preds.parquet").merge(rows, on=ROW_COL)

    past = preds[preds.window <= 2]
    assert set(past.window) == {1, 2} and past.holdout.all()  # past windows: held-out rows only, of each
    assert set(past[ROW_COL]) == set(rows[ROW_COL][(rows.window <= 2) & rows.holdout])
    deploy = rows[rows.window == 3]
    assert set(deploy[ROW_COL]) <= set(preds[ROW_COL])  # next window scored in full
    assert np.isfinite(preds.pred).all()


def test_regression_task_and_protocol_guard(tmp_path):
    cfg = _cfg(tmp_path, mode="scratch_all", task="count", max_updates=1)
    ctx = _ctx(cfg, StreamCountTask)
    run_chain(cfg, ctx=ctx)

    assert _episodes(cfg)[0]["metric"] == "mae"
    other = _cfg(tmp_path, mode="scratch_all", task="count", max_updates=1, holdout_frac=0.3)
    with pytest.raises(RuntimeError, match="protocol changed"):
        run_chain(other, ctx=_ctx(other, StreamCountTask))


def test_cli_round_trip():
    cfg = parse_args(["--dataset", "rel-f1", "--task", "driver-dnf", "--mode", "cumulative", "--seed", "3",
                      "--out_dir", "/tmp/x", "--patiences", "5", "10", "--check_every_epochs", "0.25",
                      "--mlflow_uri", "http://h:1", "--max_updates", "4"])

    assert cfg.patiences == (5, 10) and cfg.check_every_epochs == 0.25
    assert cfg.mlflow_uri == "http://h:1" and cfg.max_updates == 4 and cfg.seed == 3
    assert cfg.chain_key == "rel-f1__driver-dnf__cumulative__main"


def test_stateful_ablations_carry_their_state(tmp_path):
    ewc = _cfg(tmp_path, mode="ewc")
    res = _cfg(tmp_path, mode="reservoir")
    run_chain(ewc, ctx=_ctx(ewc))
    run_chain(res, ctx=_ctx(res))

    e = [x["cl_state"] for x in _episodes(ewc)]
    r = [x["cl_state"] for x in _episodes(res)]
    assert [x["anchor_updates"] for x in e] == [1, 2, 3] and e[0]["anchor_params"] > 0
    assert [x["buffer_seen"] for x in r] == sorted(x["buffer_seen"] for x in r) and r[-1]["buffer_rows"] > 0
    # From the second update on, the reservoir is a training source, and only of trainable rows.
    eps = _episodes(res)
    assert eps[0]["train_rows"]["buffer"] == 0 and eps[1]["train_rows"]["buffer"] > 0
    ctx = _ctx(res)
    buf = torch.load(res.seed_dir() / "ep003" / "cl_state.pt", weights_only=False)["buffer"]["row_ids"]
    held = set(ctx.wrapper.full_table.df.loc[ctx.wrapper.full_table.df[HOLDOUT_COL], ROW_COL])
    assert held.isdisjoint(buf)


def test_calibration_options_dense_anytime_and_plateau(tmp_path):
    cfg = _cfg(tmp_path, mode="scratch_all", max_updates=1, anytime_every=10, plateau_patience=0, max_steps=100,
               patiences=(4,))
    run_chain(cfg, ctx=_ctx(cfg))
    ep = _episodes(cfg)[0]

    steps = [r["step"] for r in ep["anytime"]]
    assert steps[:4] == [0, 10, 20, 30]
    hist = ep["convergence"]["history_extra"]
    assert len(hist["val_roc_auc"]) == ep["convergence"]["checks"] == len(hist["val_loss"])
    # The starting weights are validated once, recorded, and never a candidate.
    assert np.isfinite(ep["step0"]["val_loss"]) and np.isfinite(ep["step0"]["val_roc_auc"])
    assert all(step > 0 for step, _ in ep["convergence"]["history"])
    # The learning rate is the one a plateau scheduler reaches when it is stepped once per
    # validation, the step-0 one included, and it has been halved at least once.
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=0)
    for value in [ep["step0"]["val_roc_auc"]] + [v for _, v in hist["val_roc_auc"]]:
        sched.step(value)
    assert ep["final_lr"] == pytest.approx(opt.param_groups[0]["lr"]) and ep["final_lr"] < cfg.lr
    assert ep["peak_rss_gb"] > 0  # recorded after the update's leftovers are released


def test_constant_lr_is_the_default(tmp_path):
    cfg = _cfg(tmp_path, mode="scratch_all", max_updates=1)
    run_chain(cfg, ctx=_ctx(cfg))
    assert _episodes(cfg)[0]["final_lr"] == cfg.lr


def _ctx_for(cfg):
    ds = StreamDataset()
    return build_context(cfg, dataset=ds, task=StreamChurnTask(ds), text_embedder=FakeTextEmbedder(),
                         col_to_stype=STREAM_COL_TO_STYPE)


def test_budget_rule_trains_exactly_b_steps_without_validation(tmp_path):
    cfg = _cfg(tmp_path, mode="incremental", stop_rule="budget", max_steps=30, max_updates=2)
    run_chain(cfg, ctx=_ctx(cfg))

    for ep in _episodes(cfg):
        assert ep["cost"]["steps"] == 30 and ep["convergence"] is None
        assert ep["selection_rows"] is None and ep["cost"]["seconds"]["val"] == 0.0
        assert set(ep["deploy_score"]) == {"final"}


def test_init_model_is_adopted_at_the_first_update(tmp_path):
    src = _cfg(tmp_path / "src", mode="scratch_all", max_updates=1, torch_threads=1)
    run_chain(src, ctx=_ctx(src))
    init = src.seed_dir() / "ep001" / "model.pt"

    cfg = _cfg(tmp_path / "rq4", mode="cumulative", max_updates=2, init_model=str(init), torch_threads=1)
    run_chain(cfg, ctx=_ctx(cfg))
    e1, e2 = _episodes(cfg)

    assert e1["trained"] is False and e1["warm_started"] is True and e1["cost"]["steps"] == 0
    assert e2["trained"] is True and e2["warm_started"] is True
    a = pd.read_parquet(src.seed_dir() / "ep001" / "preds.parquet")
    b = pd.read_parquet(cfg.seed_dir() / "ep001" / "preds.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_update_grid_options_for_rq4():
    never = _ctx_for(_cfg("/unused", delta_i_days=0))
    monthly = _ctx_for(_cfg("/unused", delta_i_days=30, first_update="2021-01-01"))

    assert never.plan.num_updates == 1
    times = monthly.plan.update_times
    assert times[0] == pd.Timestamp("2021-01-01")
    assert all((b - a) == pd.Timedelta(days=30) for a, b in zip(times, times[1:]))
    assert never.plan.horizon_end == monthly.plan.horizon_end


def test_run_chain_restores_the_callers_thread_count(tmp_path):
    before = torch.get_num_threads()
    cfg = _cfg(tmp_path, mode="scratch_all", max_updates=1, torch_threads=1)
    run_chain(cfg, ctx=_ctx(cfg))
    assert torch.get_num_threads() == before


def test_a_complete_chain_is_recognised_without_loading_data(tmp_path, monkeypatch):
    import experiments.continuous_learning.chain_runner as cr

    cfg = _cfg(tmp_path, mode="incremental", max_updates=2)
    run_chain(cfg, ctx=_ctx(cfg))

    def no_loading(*a, **k):
        raise AssertionError("build_context must not run for a complete chain")

    monkeypatch.setattr(cr, "build_context", no_loading)
    again = run_chain(cfg)  # no ctx: would have to load data unless recognised
    assert again["status"] == "complete" and again["ran_now"] == [] and again["episodes_done"] == 2
    longer = _cfg(tmp_path, mode="incremental", max_updates=3)
    with pytest.raises(AssertionError, match="must not run"):
        run_chain(longer)  # asked for a third update: it must load data and continue
    (cfg.seed_dir() / "ep002" / "model.pt").unlink()
    with pytest.raises(AssertionError, match="must not run"):
        run_chain(cfg)  # same request, but the second update is no longer committed


NEXT = dict(selection="next_increment", holdout_frac=0.0)


def test_next_increment_selection_reports_one_window_later(tmp_path):
    cfg = _cfg(tmp_path, mode="incremental", **NEXT)
    ctx = _ctx(cfg)
    run_chain(cfg, ctx=ctx)
    rows = pd.read_parquet(cfg.chain_root() / "rows.parquet")

    assert not rows.holdout.any()  # every entity trains
    for e in _episodes(cfg):
        i = e["episode"]
        assert e["selection_source"] == "next_increment"
        assert e["selection_rows"] == e["deploy_rows"] == int((rows.window == i + 1).sum())
        assert e["report_rows"] == int((rows.window == i + 2).sum()) > 0
        primary = str(e["convergence"]["primary"])
        assert np.isfinite(e["deploy_score"][primary]) and np.isfinite(e["reported_score"][primary])
        preds = pd.read_parquet(cfg.seed_dir() / f"ep{i:03d}" / "preds.parquet").merge(rows, on=ROW_COL)
        assert preds.window.min() == i + 1  # nothing earlier than the selection window is scored
        assert set(rows[ROW_COL][rows.window >= i + 1]) == set(preds[ROW_COL])
        # The reported score is the one recomputed from the stored predictions of window i + 2.
        rep = preds[preds.window == i + 2]
        assert e["reported_score"][primary] == pytest.approx(
            metric_value(ctx.task.task_type, rep.target.to_numpy(), rep.pred.to_numpy())
        )


def test_next_increment_selection_never_trains_on_the_selection_window(tmp_path):
    cfg = _cfg(tmp_path, mode="cumulative", **NEXT)
    ctx = _ctx(cfg)
    for ep in ctx.plan.episodes:
        train = ctx.wrapper.trainable(ep.update_time).df
        lo, _ = ep.deploy_span
        assert (train[ctx.task.time_col] < lo).all()


def test_the_last_update_has_no_report_window_and_is_not_run(tmp_path):
    cfg = _cfg(tmp_path, mode="incremental", max_updates=None, max_steps=10, anytime=False, **NEXT)
    ctx = _ctx(cfg)
    summary = run_chain(cfg, ctx=ctx)

    assert summary["episodes_total"] == summary["episodes_done"] == ctx.plan.num_updates - 1
    again = run_chain(cfg)  # recognised as complete from chain.json alone
    assert again["status"] == "complete" and again["ran_now"] == []
    budget = _cfg(tmp_path, mode="incremental", stop_rule="budget", max_updates=None, **NEXT)
    assert len(planned_episodes(ctx, budget)) == ctx.plan.num_updates  # no selection: all run


def test_holdout_selection_needs_held_out_entities():
    with pytest.raises(ValueError, match="holdout_frac"):
        _ctx_for(_cfg("/unused", selection="holdout", holdout_frac=0.0))
    with pytest.raises(ValueError, match="unknown selection"):
        _ctx_for(_cfg("/unused", selection="legacy"))


def test_default_increment_is_the_task_window():
    ctx = _ctx_for(_cfg("/unused", **NEXT))
    times = ctx.plan.update_times
    assert all((b - a) == ctx.task.timedelta for a, b in zip(times, times[1:]))


def test_updates_stop_at_val_and_scoring_ends_with_the_last_reported_window(tmp_path):
    cfg = _cfg(tmp_path, mode="incremental", max_updates=None, max_steps=10, anytime=False, last_update="val", **NEXT)
    ctx = _ctx_for(cfg)
    t_val = pd.Timestamp(StreamDataset().val_timestamp)
    eps = planned_episodes(ctx, cfg)

    assert t_val in ctx.plan.update_times and eps[-1].update_time == t_val
    assert len(eps) < ctx.plan.num_updates - 1  # the data goes on after t_val; the updates do not
    summary = run_chain(cfg, ctx=ctx)
    assert summary["episodes_done"] == len(eps)
    last = eps[-1].index
    rows = pd.read_parquet(cfg.chain_root() / "rows.parquet")
    for e in _episodes(cfg):
        preds = pd.read_parquet(cfg.seed_dir() / f"ep{e['episode']:03d}" / "preds.parquet").merge(rows, on=ROW_COL)
        assert preds.window.min() == e["episode"] + 1 and preds.window.max() == last + 2
    again = run_chain(cfg)  # recognised as complete from chain.json alone
    assert again["status"] == "complete" and again["ran_now"] == []


def test_score_after_last_adds_windows_to_a_budget_chain(tmp_path):
    kw = dict(mode="incremental", stop_rule="budget", max_steps=5, max_updates=None, anytime=False,
              last_update="val", stale_windows=1, **NEXT)
    base, more = _cfg(tmp_path / "a", **kw), _cfg(tmp_path / "b", score_after_last=1, **kw)
    ctx = _ctx_for(base)
    last = planned_episodes(ctx, base)[-1].index

    # without a selection window the chain ends on the window right after the last update
    assert last_scored_window(ctx, base) == last + 1 and last_scored_window(ctx, more) == last + 2
    for cfg, final in ((base, last + 1), (more, last + 2)):
        run_chain(cfg, ctx=ctx)
        rows = pd.read_parquet(cfg.chain_root() / "rows.parquet")
        for e in _episodes(cfg):
            preds = pd.read_parquet(cfg.seed_dir() / f"ep{e['episode']:03d}" / "preds.parquet").merge(rows, on=ROW_COL)
            assert preds.window.min() == e["episode"] + 1
            assert preds.window.max() == min(e["episode"] + 2, final)


def test_windows_without_a_metric_are_passed_over(tmp_path):
    cfg = _cfg(tmp_path, mode="incremental", max_updates=2, max_steps=10, anytime=False, **NEXT)
    ctx = _ctx_for(cfg)
    # Window 3 keeps one class only, so it has no AUROC.
    rows = ctx.rows.copy()
    full = ctx.wrapper.full_table.df
    drop = set(rows[ROW_COL][(rows.window == 3) & (rows.target > 0)])
    assert drop
    keep = ~full[ROW_COL].isin(drop).to_numpy()
    ctx.wrapper.full_table.df = full[keep].reset_index(drop=True)
    ctx.rows = rows[~rows[ROW_COL].isin(drop)].reset_index(drop=True)
    ctx.defined = defined_windows(ctx.rows, ctx.plan.num_windows, True)

    assert not ctx.defined[3] and ctx.defined[2] and ctx.defined[4]
    assert eval_windows(ctx, cfg, ctx.plan.episodes[0]) == (2, 4)
    assert eval_windows(ctx, cfg, ctx.plan.episodes[1]) == (4, 5)
    run_chain(cfg, ctx=ctx)
    first, second = _episodes(cfg)
    assert (first["deploy_window"], first["report_window"], first["skipped_windows"]) == (2, 4, 1)
    assert (second["deploy_window"], second["report_window"], second["skipped_windows"]) == (4, 5, 1)
    assert np.isfinite(first["reported_score"][str(first["convergence"]["primary"])])
    # Both updates name the start of their two windows, so a reported window
    # shared by several updates can be counted once.
    bounds = ctx.plan.window_bounds
    assert pd.Timestamp(first["deploy_window_start"]) == bounds(2)[0]
    assert pd.Timestamp(first["report_window_start"]) == bounds(4)[0]
    assert pd.Timestamp(second["deploy_window_start"]) == pd.Timestamp(first["report_window_start"])
    assert first["report_rows"] == int((ctx.rows.window == 4).sum())


@pytest.mark.parametrize("mode", ["scratch_all", "incremental", "ewc", "shrink_perturb"])
def test_an_increment_without_new_labels_carries_the_model_over(tmp_path, mode):
    cfg = _cfg(tmp_path, mode=mode, max_updates=3, max_steps=10, anytime=False, **NEXT)
    ctx = _ctx_for(cfg)
    # Remove the rows that become labelled at the second update.
    ep = ctx.plan.episodes[1]
    full = ctx.wrapper.full_table.df
    t = full[ctx.task.time_col]
    gone = ((t > ep.new_after) & (t <= ep.labelled_until)).to_numpy()
    assert gone.any()
    ids = set(full[ROW_COL][gone])
    ctx.wrapper.full_table.df = full[~gone].reset_index(drop=True)
    ctx.rows = ctx.rows[~ctx.rows[ROW_COL].isin(ids)].reset_index(drop=True)
    ctx.defined = defined_windows(ctx.rows, ctx.plan.num_windows, True)  # those rows were a window too

    summary = run_chain(cfg, ctx=ctx)
    assert summary["episodes_done"] == 3
    one, two, three = _episodes(cfg)
    assert two["carried_over"] and not two["trained"] and two["cost"]["steps"] == 0 and two["new_rows"] == 0
    assert not one["carried_over"] and not three["carried_over"] and three["cost"]["steps"] > 0
    a = torch.load(cfg.seed_dir() / "ep001" / "model.pt")
    b = torch.load(cfg.seed_dir() / "ep002" / "model.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert np.isfinite(two["reported_score"]["final"])


def test_min_steps_follow_the_newest_increment():
    cfg = _cfg("/unused", min_steps=2000, max_steps=10_000, batch_size=128)
    assert min_steps_for(cfg, 22) == 200          # floor
    assert min_steps_for(cfg, 12_800) == 1000     # 10 passes
    assert min_steps_for(cfg, 10**6) == 2000      # cap
    cfg.min_new_passes = None
    assert min_steps_for(cfg, 22) == 2000
    cfg.max_steps = 500
    assert min_steps_for(cfg, 22) == 500


def test_first_update_needs_min_initial_rows():
    small = _ctx_for(_cfg("/unused", **NEXT))
    large = _ctx_for(_cfg("/unused", min_initial_rows=600, **NEXT))
    assert large.plan.update_times[0] > small.plan.update_times[0]
    assert len(large.wrapper.trainable(large.plan.update_times[0]).df) >= 600
    assert set(large.plan.update_times) <= set(small.plan.update_times)  # same grid, later start
    assert large.protocol.hash() != small.protocol.hash()


def test_check_interval_follows_the_minimum_steps():
    cfg = ChainConfig("d", "t", "incremental", 0, "/tmp/x")
    assert cfg.patiences == (5,) and cfg.check_min_div == 20
    assert _check_interval(cfg, 10**6, 22) == 10          # 200-step minimum
    assert _check_interval(cfg, 10**6, 12_800) == 50      # 1,000-step minimum
    assert _check_interval(cfg, 10**6, 10**6) == 100      # 2,000-step minimum
    assert _check_interval(cfg, 10**6) == 100             # no increment size known
    fixed = ChainConfig("d", "t", "incremental", 0, "/tmp/x", check_min_div=None)
    assert _check_interval(fixed, 10**6, 22) == 100


@pytest.mark.parametrize("mode", ["replay_p50", "cumulative"])
def test_stage1_stopping_rule_inside_a_chain(tmp_path, monkeypatch, mode):
    """The settings of the main runs, scaled down: selection on the next window, patience 5, a minimum
    number of steps that follows the new rows, a check interval that follows the minimum, and model.pt
    holding the weights of the best validation loss."""
    import experiments.continuous_learning.chain_runner as cr

    snapshots = {}

    class Spy(ConvergenceCallback):
        def on_validation_end(self, trainer, pl_module):
            weights = {k: v.detach().cpu().clone() for k, v in pl_module.model.state_dict().items()}
            snapshots[(self.save_dir.name, int(trainer.global_step))] = weights
            super().on_validation_end(trainer, pl_module)

    monkeypatch.setattr(cr, "ConvergenceCallback", Spy)
    cfg = _cfg(tmp_path, mode=mode, patiences=(5,), max_steps=300, min_steps=200, min_steps_floor=20,
               min_new_passes=20.0, check_every=100, check_min_div=10, check_min_steps=1, anytime=False, **NEXT)
    summary = run_chain(cfg, ctx=_ctx(cfg))

    assert summary["status"] == "complete" and summary["episodes_done"] == 3
    intervals = set()
    for e in _episodes(cfg):
        conv = e["convergence"]
        minimum = min_steps_for(cfg, e["new_rows"])
        every = _check_interval(cfg, sum(e["train_rows"].values()), e["new_rows"])
        intervals.add(every)
        assert conv["min_steps"] == minimum and e["check_every"] == every == max(1, minimum // 10)
        history = conv["history"]
        assert [s for s, _ in history] == [every * (i + 1) for i in range(len(history))]

        # Replay the rule: stop at the first check at or after the minimum with 5 checks since the best.
        best, best_step, since, stop = None, None, 0, None
        for step, value in history:
            if best is None or value < best:
                best, best_step, since = value, step, 0
            else:
                since += 1
            if since >= 5 and step >= minimum:
                stop = step
                break
        stopped = conv["patience"]["5"]
        assert stopped["hit_cap"] == (stop is None)
        if stop is not None:
            assert stopped["stop_step"] == stop == history[-1][0] == e["cost"]["steps"]
        assert stopped["best_step"] == best_step and stopped["best_value"] == pytest.approx(best)
        assert np.isfinite(e["step0"]["val_loss"])

        ep_dir = cfg.seed_dir() / f"ep{e['episode']:03d}"
        saved = torch.load(ep_dir / "model.pt")
        at_best = snapshots[(ep_dir.name, best_step)]
        assert set(saved) == set(at_best) and all(torch.equal(saved[k].cpu(), at_best[k]) for k in saved)
        if best_step != history[-1][0]:  # the last weights are not the ones kept
            last = snapshots[(ep_dir.name, history[-1][0])]
            assert not all(torch.equal(saved[k].cpu(), last[k]) for k in saved)
    assert len(intervals) > 1  # the interval did follow the size of the increment


def test_reference_run_trains_to_the_cap_with_dense_early_checks(tmp_path, monkeypatch):
    """The From Scratch(all) reference: a fixed number of steps, no early stopping, checks every few steps
    at first and coarser later, model.pt holding the best validation loss, and only the selection and the
    reported window scored."""
    import experiments.continuous_learning.chain_runner as cr

    snapshots = {}

    class Spy(ConvergenceCallback):
        def on_validation_end(self, trainer, pl_module):
            weights = {k: v.detach().cpu().clone() for k, v in pl_module.model.state_dict().items()}
            snapshots[(self.save_dir.name, int(trainer.global_step))] = weights
            super().on_validation_end(trainer, pl_module)

    monkeypatch.setattr(cr, "ConvergenceCallback", Spy)
    cfg = _cfg(tmp_path, mode="scratch_all", patiences=(1_000_000,), max_steps=60, check_min_steps=5,
               check_every=20, check_dense_until=20, anytime=False, stale_windows=0, **NEXT)
    summary = run_chain(cfg, ctx=_ctx(cfg))
    rows = pd.read_parquet(cfg.chain_root() / "rows.parquet")

    assert summary["status"] == "complete" and summary["episodes_done"] == 3
    for e in _episodes(cfg):
        i, conv = e["episode"], e["convergence"]
        assert e["cost"]["steps"] == 60 and e["check_every"] == 5 and e["check_dense_until"] == 20
        assert [s for s, _ in conv["history"]] == [5, 10, 15, 20, 40, 60]
        stopped = conv["patience"]["1000000"]
        assert stopped["hit_cap"] and stopped["stop_step"] == 60
        best_step, best = min(conv["history"], key=lambda sv: (sv[1], sv[0]))
        assert stopped["best_step"] == best_step and stopped["best_value"] == pytest.approx(best)
        ep_dir = cfg.seed_dir() / f"ep{i:03d}"
        saved, at_best = torch.load(ep_dir / "model.pt"), snapshots[(ep_dir.name, best_step)]
        assert set(saved) == set(at_best) and all(torch.equal(saved[k].cpu(), at_best[k]) for k in saved)
        assert e["anytime"] == []
        preds = pd.read_parquet(ep_dir / "preds.parquet").merge(rows, on=ROW_COL)
        assert set(preds.window) == {i + 1, i + 2}


def test_dense_check_schedule_is_validated_and_parsed():
    cfg = ChainConfig("d", "t", "scratch_all", 0, "/tmp/x", check_dense_until=200)
    assert _check_interval(cfg, 10**6, 22) == _check_interval(cfg, 10**6, 10**6) == 10
    with pytest.raises(ValueError):
        _check_interval(ChainConfig("d", "t", "scratch_all", 0, "/tmp/x", check_dense_until=250), 10**6, 22)
    parsed = parse_args(["--dataset", "d", "--task", "t", "--mode", "scratch_all", "--seed", "0", "--out_dir", "o",
                         "--check_dense_until", "200", "--patiences", "1000000", "--anytime", "false"])
    assert parsed.check_dense_until == 200 and parsed.patiences == (1_000_000,) and parsed.anytime is False
    assert parse_args(["--dataset", "d", "--task", "t", "--mode", "m", "--seed", "0",
                       "--out_dir", "o"]).check_dense_until is None


def test_cl_tuning_variants_differ_from_their_default_in_one_value():
    ewc, sp = get_mode("ewc"), get_mode("shrink_perturb")
    lambdas = {get_mode(n).ewc_lambda for n in ("ewc_l10", "ewc", "ewc_l1000")}
    assert lambdas == {10.0, 100.0, 1000.0}
    for name in ("ewc_l10", "ewc_l1000"):
        m = get_mode(name)
        assert (m.warm_start, m.history, m.new_share, m.shrink, m.ablation) == (True, ewc.history, None, None, True)
    settings = {(get_mode(n).shrink, get_mode(n).perturb) for n in
                ("shrink_perturb", "shrink_perturb_s20", "shrink_perturb_s80", "shrink_perturb_p001", "shrink_perturb_p50")}
    assert settings == {(0.4, 0.1), (0.2, 0.1), (0.8, 0.1), (0.4, 0.01), (0.4, 0.5)}
    for name in ("shrink_perturb_s20", "shrink_perturb_s80", "shrink_perturb_p001", "shrink_perturb_p50"):
        m = get_mode(name)
        assert (m.warm_start, m.history, m.new_share, m.ewc_lambda) == (True, sp.history, sp.new_share, None)
