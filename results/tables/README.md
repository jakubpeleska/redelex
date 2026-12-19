# Summary tables for the paper

Small tables only; the full tidy tables stay outside git in `results/stage1/` and `results/stage2/`
(on RCI and on potato, see `results/stage1/MANIFEST.md`).

| File | Content | Built by |
|---|---|---|
| `stage2_per_seed_scores.csv` | rel-amazon: task score, steps, samples and training hours per policy and seed | `scripts/stage1/stage2_summary.py` |
| `stage1_test_split_scores.csv` | RelBench test-split score of the last From Scratch(all) model of every stage-1 chain | `scripts/stage1/later_scores.py` |
| `stage1_decay_from_scratch.csv` | Decay S(k) of From Scratch(all) at every age k, per task and seed | `scripts/stage1/later_scores.py` |
