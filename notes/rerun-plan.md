# Incremental RDL rerun plan

Oct 15, 2026 · @Jakub Peleška

> Snapshot of the Claude Doc "Incremental RDL Rerun Plan" (https://claude.ai/artifact/5QMxFGYwT13mm9cHfPgxzT), revision 16, taken 2026-10-26. The doc is the living copy; status since then is in `notes/PROGRESS.md`.

Every incremental-learning experiment is rerun with training to convergence. No earlier result is reused, and nothing launches on RCI until notebooks on rel-f1 have tested the whole methodology and passed five review checkpoints.

## Decisions

The main grid has 5 configurations, each run as 5 independent chains: seed s continues its own model through every episode.

| Config | Init | Training rows |
| --- | --- | --- |
| scratch\_all | random | all labelled history |
| scratch\_last | random | the last episode only |
| cumulative | warm (own previous model) | uniform over all labelled data |
| replay\_p50 | warm | 50% last episode, 50% older history |
| incremental | warm | the last episode only |

- **Ablations, later.** Run on a dataset subset chosen after the main results: replay p ∈ {0.25, 0.75}; scratch last-k with k ∈ {2, 4, 8}; EWC; bounded reservoir replay; shrink-and-perturb; optionally LwF, DER++ and adapters; the RQ4 grid of update interval × steps per update; the RelGNN backbone. The notebooks test all of them first.
- **Datasets.**
  - Main grid: rel-f1, rel-trial, rel-stack, rel-hm, rel-amazon, rel-ratebeer.
  - rel-event, if it keeps at least 5 episodes (previously 10 and 9; its database span is corrupt and the user-ignore hash fails).
  - rel-avito in the appendix (2 episodes).
  - Any task with fewer than 5 episodes goes to the appendix.
- **Compute.** RCI only, up to 6 concurrent GPUs. A100 partitions are preferred wherever cost is measured. The potato GPUs are still blocked.
- **Storage.** RCI has no per-user quota and 33 TB free; old outputs take about 377 GB. Nothing is deleted unless requested.
- **Old results.** None are reused: training now runs to convergence and the code changes.

## Evaluation protocol

Each model is scored on the next episode, which is never used for training or for deciding when to stop. That removes the selection bias found in the current pipeline.

1. **Update times.** Updates happen at T₁ < T₂ < …, spaced by ΔI (default: the native RelBench validation span). Anchors sit on a uniform Δw grid.
2. **Label delay.** At Tₑ, only anchors with t ≤ Tₑ − Δw have complete labels, so only those rows are trainable.
3. **Update.** Each configuration trains on its own rows (Decisions table). Every step computes loss and gradient on one batch of 128.
4. **Stopping.** Every N optimizer steps, training pauses for a forward-only check of held-out-entity loss over the whole last episode. It stops after P checks without improvement and restores the best checkpoint. N is a step count, not a batch size.
5. **Main score.** The updated model Mₑ predicts every anchor of the next episode \[Tₑ, Tₑ₊₁), on all entities. The metric is AUROC for binary tasks and MAE for regression.
6. **Staleness.** Mₑ is also scored on later episodes. That gives R\[e, e+k\] and the staleness penalty S(k).
7. **Anytime curve.** During each update, the next episode (subsample of at most 25k rows) is scored at steps 0, 10, 25, 50, …. It gives steps-to-target, area under the curve and cost. It is reported only; nothing is decided from it.
8. **Aggregation.** Per task: mean over episodes, with the spread over 5 chains. Across tasks: average rank, plus Friedman and Wilcoxon–Holm tests.

**Why not stop on the next episode.** Selecting on the reported window inflates the score, by a different amount per method. And at Tₑ its labels do not exist yet, so no deployed system could stop that way.

**Why not check after every batch.** One check is a forward pass over the selection set: about 120 batches on rel-stack, so roughly 100× the training cost per step. Consecutive steps also barely change the model, so per-step checks are mostly noise. On rel-f1 a check is a single batch, which is why notebook 03 tests small and epoch-relative intervals.

## One update step

_Diagram (training, stopping and scoring windows of one update) is in the Claude Doc only._

Training uses the non-held-out rows labelled by T(e). The held-out entities of the last episode decide when to stop. The next episode, never seen in training or stopping, gives the main score.

## Held-out entities

A fixed 10% of each database's entities (drivers in rel-f1, users in rel-stack) never contribute training labels. They exist to decide when to stop and to measure forgetting honestly.

- **Selection.** Entities are chosen once by hashing their IDs. The set is identical for every task, configuration, seed and episode.
- **Rule.** Their task rows are never trained on, in any episode, through any loader (new data, history replay, reservoir buffer). Their database rows stay in the graph as message-passing context.
- **Use 1: stopping.** At Tₑ the validation set is their rows across the whole last episode. That data exists at Tₑ and was never trained on.
- **Use 2: forgetting (BWT).** Their rows in past episodes were never trained on, so scoring later models on them measures retention without the tautology that broke the old BWT.
- **Why by entity.** A random row split leaks entity identity through correlated rows (the same driver every race). A split by time would delay the training data and add staleness.
- **Cost.** Every configuration trains on about 10% fewer labels.
- **Small-data risk.** rel-f1 has about 45 active drivers per episode, so 10% is 4–5 drivers. Notebook 02 measures that noise and may set 20–25%, or a stratified split, for rel-f1.

## Methodology code

A new lean training driver replaces Ray Tune and its best-of-5 parent selection. The legacy driver stays untouched. Every module gets unit tests on CPU with synthetic data.

| Component | Location | What it does |
| --- | --- | --- |
| Protocol | redelex/continual/protocol.py | Update times, episode spans, explicit label-delay cutoff, entity holdout hash, pinned R index convention |
| Custom anchors | make\_anchor\_table, ContinuousWrapper.from\_anchors | Task tables at any anchor stride or phase via RelBench make\_table; tested equal to the native tables |
| Holdout threading | ContinuousWrapper.get\_table(part=…) | Excludes held-out rows from every training path; a loader guard fails on any leak |
| Mixture loader | redelex/loaders/mixture.py | One sampler giving an exact sample share p of new data |
| Convergence | ConvergenceCallback, validation loss | Forward-only check every N steps, two patience values in one run, safety cap, constant LR |
| Cost meter | CostMeterCallback | Synchronized timing buckets (train, data, validation, anytime, scoring), step and sample counts, GPU name |
| Anytime evaluation | AnytimeEvalCallback | Scores the next episode at fixed steps without disturbing training |
| Modes | cl\_modes.py | Main and ablation rosters; cold modes refuse warm weights; shrink-and-perturb |
| Driver | chain\_runner.py | Data loaded once, per-seed chains, resume from a file manifest, stops before the Slurm deadline, MLflow as a mirror |
| Scoring | score\_chain.py | Writes predictions per episode inline (holdout column included); replaces the separate prediction pass |
| Analysis | redelex/continual/analysis.py | R matrix, staleness S(k), holdout BWT, anytime AUC, steps-to-target, deployment timeline, Pareto front, ranks and tests |
| RelGNN (last) | relgnn.py | Atomic-route message passing behind the existing GNN interface |

## Notebooks

Ten notebooks in notebooks/methodology/ test every piece of methodology on rel-f1 before any experiment. Each one ends in pass/fail assertions. They run on the local CPU at smoke scale, and headless on RCI GPUs through papermill at full scale.

| # | Notebook | Gate |
| --- | --- | --- |
| 00 | Environment and data profile: rel-f1 episode grids, rows, entities and anchors; CPU and A100 step-time benchmark | data loads; benchmark recorded |
| 01 | Anchor tables: native equivalence, dense Δw/4 grid, phase shifts, horizon choice | exact match with native tables |
| 02 | Label delay and holdout: rows removed by the cutoff, holdout entities per episode, noise at 10/20/25%, leak audit for every mode | zero leaks; holdout fraction chosen |
| 03 | Convergence calibration (RCI): check interval N, patience P1/P2, safety cap, loss vs metric, constant vs plateau LR | ≥95% stop before the cap |
| 04 | Anytime evaluation and cost meter: no effect on training, timing buckets, mixing shares | identical weights; buckets within 5% |
| 05 | Strategies smoke: main and ablation rosters over 3 episodes, warm vs cold, EWC, buffer, resume | all mechanics checks pass |
| 06 | Lineage, scoring and analysis: R, holdout BWT, S(k), anytime AUC, steps-to-target, ranks | schemas and index mapping verified |
| 07 | Deployment simulation (RQ4) on driver-dnf: update interval × steps per update, timeline score, Pareto | every anchor covered |
| 08 | Cost model and budget: GPU-hours per chain, makespan on 6 GPUs, partition fit | total fits the agreed budget |
| 09 | RelGNN backbone (later): port checks, rel-trial vs GraphSAGE | forward and short-training parity |

## Review checkpoints

No grid launches before checkpoint E. Jakub reviews the executed notebooks at each step.

1. **A**, after notebooks 00–02: protocol, horizon and holdout fraction.
2. **B**, after 03–04: convergence settings (N, P1, P2, cap, validation signal, LR).
3. **C**, after 05–07: strategies, analysis definitions and the RQ4 design.
4. **D**, after 08: the compute budget for the full rerun.
5. **E**: a pilot of the full main grid on rel-f1 and rel-trial. Its analysis is reviewed before the full launch.

## Checkpoint A results (rel-f1, CPU, smoke scale)

Notebooks 00–02 pass their gates. Approved on 15 Oct: a 20% holdout on rel-f1, and the standard calibration scope.

| Check | Result |
| --- | --- |
| Updates on the uniform grid | driver-position 14, driver-dnf 14, driver-top3 5 (September: 11, 11, 2), so driver-top3 now qualifies for the main grid |
| Native tables reproduced | 9 of 9 (3 tasks × train/val/test) row for row; the uniform grid adds 72–142 anchors RelBench's splits leave out |
| Label delay | defers 0.6–1.4% of a window's rows to the next update; no training row ever has t > T − Δw |
| Held-out drivers per update | at 10%: minimum 4 (median 8); at 20%: minimum 8 (median 9–16) |
| Stopping-signal noise at 20% | AUROC ±0.07 (driver-dnf) and ±0.08 (driver-top3); MAE ±0.8 (driver-position) |
| Leak audit | 0 held-out entities among 5,120 training seeds, in each of 8 regimes |
| CPU cost | 0.68 s per training step (8 threads, shared box), so notebook 03 runs on RCI GPUs |

Proposed: a 20% holdout for rel-f1, the smallest fraction with at least 8 held-out drivers at every update. The stopping signal stays noisy at that size; notebook 03 measures how much that costs in next-window score.

## Status after the smoke runs

Every methodology notebook passes at smoke scale on CPU; the remaining steps need RCI GPUs, and wait for the branch to be pushed.

| Notebook | Smoke result (rel-f1, CPU) |
| --- | --- |
| 03a/03b convergence | probes and rule replay run end to end; a real choice needs the full RCI probes |
| 04 anytime + cost meter | weights bit-identical with and without anytime evaluation (single-threaded); buckets cover 99% of wall-clock; measured shares 0.488 and 0.247 for p = 0.5 and 0.25 |
| 05 every regime | all 13 regimes train on exactly their defined rows; warm step 0 within 0.014 of the previous model; EWC and reservoir state carried; resume identical |
| 06 analysis | R, S(k), held-out BWT, anytime AUC, steps-to-target and ranks computed from per-seed chains |
| 07 RQ4 simulation | shared model at t0, every configuration scored on the same anchors, bootstrap intervals, Pareto front |
| 08 budget | drafted; needs the calibration and per-dataset A100 benchmarks |

Finding: training is bit-reproducible only on one CPU thread. Multi-threaded scatter-add (and GPU atomics) accumulate in varying order, so two identical 8-thread runs drift from the second update on. Bitwise checks run single-threaded; GPU results are reproducible statistically, across the 5 seeds.

Next, after the push:

1. Reset the RCI clone and rebuild its environment.
2. Run the 03a calibration shards.
3. Run notebook 00 and the per-dataset benchmarks on an A100.
4. Run 03b and 08, then review checkpoint B.

## Settings decided in the notebooks

These defaults hold until the named notebook settles them.

| Setting | Default | Settled in |
| --- | --- | --- |
| Horizon and anchor grid | uniform calendar grid, stride Δw | 01 |
| Update interval ΔI | native RelBench validation span | 01 |
| Holdout fraction | 10% (20–25% or stratified for rel-f1 if noisy) | 02 |
| Check interval N | fixed {10, 25, 50, 100} steps vs about ¼ epoch | 03 |
| Patience P1, P2 | from {3, 5, 10, 20} | 03 |
| Safety cap | chosen so ≥95% of runs stop before it | 03 |
| Validation signal | held-out loss | 03 |
| Learning rate | Adam 1e-3, constant | 03 |
| EWC λ, shrink-and-perturb (λ, σ) | literature defaults plus a sensitivity check | 05 |

## RCI launch changes

These come after checkpoint D, once the budget is approved.

- Raise the concurrent-GPU cap in submit\_rci\_grid.py from 4 to 6 and fix the two tests that pin it.
- New chain job script whose key includes mode, variant and seed. This fixes the collision where sweep arms shared markers and model directories.
- Size jobs from the notebook-08 budget instead of the static cost tables, stopping each job before its Slurm deadline.
- Register the new rosters, and precompute anchor and row tables. Materialize rel-avito and rel-event on RCI.
- Retire the old prediction job; a backfill job scores any episode that is missing predictions.

## Risks

| Risk | Mitigation |
| --- | --- |
| rel-f1 holdout is only 4–5 drivers per episode, so stopping is noisy | Notebook 02 measures it; a larger or stratified holdout for rel-f1 |
| Held-out entities still appear in the graph as context | BWT on them is reported as a diagnostic only |
| A100 and V100 timings are not comparable | Steps and samples are the primary cost units; GPU time only from A100 runs |
| Long convergence tail on rel-hm (52 episodes) and rel-amazon (224 GB jobs) | Jobs stop before the deadline and resume; runs hitting the cap are reported |
| Dense RQ4 anchors share label windows, so rows are correlated | Block-bootstrap intervals; compare only within one anchor grid |
| The uniform anchor grid changes rel-f1 row counts | Stated in the paper |

## Step 0

These run right after approval, before any methodology code.

- [x] Publish this plan as a doc
- [x] Update the project memory: 6 RCI GPUs, potato GPUs blocked, venue undecided, rerun with convergence, notebooks before experiments
- [x] Build on Jakub's restarted branch (develop + WIP 474259e); the 59 September commits stay on a local archive branch, archive/september-cl
- [x] Delete scripts/transfer\_probe.py; re-create notes/ (draft plan, PROGRESS, DECISIONS) on the new base and commit
- [x] Reset the RCI clone to the GitHub branch (474259e) and remove its untracked analysis\_out/; logs/, data/, .cache/ and .venv/ kept
- [ ] Jakub pushes the notes commit; RCI then resets to it
