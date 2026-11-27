"""Summarize matched release-policy evaluation JSON files by policy and scenario."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

BACKENDS = ("isaacgym", "mjlab")
POLICIES = ("teacher", "holosoma", "original")


def aggregate(runs):
    rows = [row for run in runs for row in run["results"]]
    walks = [row for row in rows if row["scenario"].startswith(("forward", "backward"))]
    sums = {key: sum(row[key] for row in rows) for key in (
        "falls", "timeouts", "traversals", "near_limit_steps", "world_steps", "lower_reward", "upper_reward",
    )}
    worlds = sum(run["worlds"] for run in runs)
    peaks = [run["torch_peak_allocated_mib"] for run in runs if run["torch_peak_allocated_mib"] is not None]
    return {
        "early_terminations": int(sums["falls"]),
        "early_by_seed": [int(sum(row["falls"] for row in run["results"])) for run in runs],
        "timeouts": int(sums["timeouts"]),
        "traversals": int(sums["traversals"]),
        "walking_mae_m_s": sum(row["vx_abs_error"] for row in walks) / sum(row["world_steps"] for row in walks),
        "lower_return_mean": sums["lower_reward"] / worlds,
        "upper_return_mean": sums["upper_reward"] / worlds,
        "near_limit_world_steps_pct": 100 * sums["near_limit_steps"] / sums["world_steps"],
        "peak_speed_ratio": max(row["max_speed_ratio"] for row in rows),
        "mean_world_steps_per_second": mean(run["world_steps_per_second"] for run in runs),
        "peak_torch_mib": max(peaks, default=None),
    }


def protocol(run):
    return (
        run["steps"], run["worlds"], run["max_episode_steps"], run["scenarios"],
        [(row["route"], row["scenario"], row["worlds"]) for row in run["results"]],
    )


def summarize(folder, seeds):
    records = {}
    summary = {}
    for policy in POLICIES:
        for backend in BACKENDS:
            for seed in seeds:
                path = folder / f"{backend}-{policy}-seed{seed}.json"
                run = json.loads(path.read_text())
                if (run["backend"], run["policy"], run["seed"]) != (backend, policy, seed):
                    raise ValueError(f"Run metadata does not match its filename in {path}")
                records[backend, policy, seed] = run
        for seed in seeds:
            if protocol(records["isaacgym", policy, seed]) != protocol(records["mjlab", policy, seed]):
                raise ValueError(f"Unmatched rollout protocols for {policy}, seed {seed}")
        summary[policy] = {
            backend: aggregate([records[backend, policy, seed] for seed in seeds])
            for backend in BACKENDS
        }
        by_seed = [aggregate([records["isaacgym", policy, seed]]) for seed in seeds]
        summary[policy]["isaacgym_seed_range"] = {}
        for metric in ("early_terminations", "traversals", "walking_mae_m_s", "lower_return_mean", "upper_return_mean"):
            values = [result[metric] for result in by_seed]
            summary[policy]["isaacgym_seed_range"][metric] = [min(values), max(values)]

    (folder / "rollout-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    rows = [
        {"backend": backend, "policy": policy, "seed": seed, **row}
        for (backend, policy, seed), run in records.items() for row in run["results"]
    ]
    with (folder / "rollout-by-case.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 7])
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder, args.seeds), indent=2))


if __name__ == "__main__":
    main()
