"""Item 6 of the away plan: choose one EWC strength and one shrink-and-perturb setting from the
seed-0 tuning runs on the five ablation tasks. CPU only, reads a score table only.

    python cl_choice.py <scores.parquet> [<family>=<mode>,<mode>,...:<default mode> ...]

<scores.parquet> is written by scripts/stage1/scores.py over the tuning chains. The rule of the plan:
per task, the validation score of a setting is its selection-window score over all updates, weighted
by rows; settings are ranked within each task (1 = best); the setting with the best average rank
over the tasks is taken; on a tie the literature default is taken. Test data play no part."""
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 220, "display.max_columns", 40)
FAMILIES = {"EWC": (["ewc_l10", "ewc", "ewc_l1000"], "ewc"),
            "shrink-and-perturb": (["shrink_perturb", "shrink_perturb_s20", "shrink_perturb_s80", "shrink_perturb_p001",
                                    "shrink_perturb_p50"], "shrink_perturb")}
TASKS = 5


def choose(S: pd.DataFrame, name: str, modes: list, default: str) -> int:
    s = S[S["mode"].isin(modes)]
    g = s.groupby(["db", "task", "variant", "mode"])
    per = pd.DataFrame({"score": g.apply(lambda f: np.average(f.s, weights=f.rows), include_groups=False),
                        "updates": g["update"].nunique(), "rows": g["rows"].sum()}).reset_index()
    score = per.pivot(index=["db", "task", "variant"], columns="mode", values="score").reindex(columns=modes)
    updates = per.pivot(index=["db", "task", "variant"], columns="mode", values="updates").reindex(columns=modes)
    rows = per.pivot(index=["db", "task", "variant"], columns="mode", values="rows").reindex(columns=modes)
    print(f"\n== {name}: validation score per task (higher is better; MAE with a minus sign) ==")
    print(score.round(5).to_string())
    problems = []
    if len(score) != TASKS:
        problems.append(f"{len(score)} tasks instead of {TASKS}")
    if score.isna().any().any():
        problems.append("a setting has no score on a task")
    if (updates.nunique(axis=1) > 1).any() or (rows.nunique(axis=1) > 1).any():
        problems.append("the settings were not scored on the same updates and rows")
        print(updates.to_string(), rows.to_string(), sep="\n")
    if problems:
        print(f"NO CHOICE for {name}:", "; ".join(problems))
        return 1
    rank = score.rank(axis=1, ascending=False, method="average")
    mean = rank.mean().sort_values()
    print("-- rank within each task, and the average rank --")
    print(rank.to_string())
    print(mean.round(3).to_string())
    best = [m for m in modes if abs(mean[m] - mean.iloc[0]) < 1e-9]
    if len(best) == 1:
        print(f"CHOICE for {name}: {best[0]} (best average rank {mean.iloc[0]:.3f})")
    elif default in best:
        print(f"CHOICE for {name}: {default} (tie between {best}; the literature default is taken)")
    else:
        print(f"NO CHOICE for {name}: tie between {best}, and the literature default {default} is not among them")
        return 1
    return 0


def main() -> int:
    S = pd.read_parquet(sys.argv[1])
    S = S[(S.seed == 0) & (S.window == S.deploy_window) & S.value.notna() & ~S.carried_over].copy()
    S["s"] = S.value * np.where(S.metric == "mae", -1.0, 1.0)
    given = {}
    for arg in sys.argv[2:]:
        name, rest = arg.split("=")
        modes, default = rest.split(":")
        given[name] = (modes.split(","), default)
    families = given or FAMILIES
    return max(choose(S, name, modes, default) for name, (modes, default) in families.items())


if __name__ == "__main__":
    sys.exit(main())
