# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an experiment and aggregate its saved metrics."""

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from check_modifications import check_modifications

TIMEOUT_MULTIPLIER = 1.5
EXPERIMENT_NAME_MAX_LENGTH = 80
EXPERIMENT_DESCRIPTION_MAX_LENGTH = 1000
SUPPORTED_SUFFIXES = (
    ".mps",
    ".mps.gz",
    ".mps.bz2",
    ".lp",
    ".lp.gz",
    ".lp.bz2",
    ".qps",
    ".qps.gz",
    ".qps.bz2",
)


def compute_improvement(
    result: dict, baseline: dict, field: str, *, symmetric: bool = True
) -> float:
    """Compute signed improvement, using the baseline magnitude when symmetric=False."""
    solved = {"Optimal", "FeasibleFound", "Infeasible"}
    current_solved, baseline_solved = (
        result["status"] in solved,
        baseline["status"] in solved,
    )
    if not current_solved or not baseline_solved:
        return float(current_solved) - float(baseline_solved)
    if result["status"] == baseline["status"] == "Infeasible":
        return 0.0
    if "Infeasible" in (result["status"], baseline["status"]):
        raise ValueError(
            "Cannot compare feasible and proven infeasible outcomes"
        )
    sense = result["sense"]
    if sense not in {"minimize", "maximize"} or sense != baseline["sense"]:
        raise ValueError("Objective senses must match")
    value, reference = result[field], baseline[field]
    valid = value is not None and math.isfinite(value)
    reference_valid = reference is not None and math.isfinite(reference)
    if not valid or not reference_valid:
        return float(valid) - float(reference_valid)
    sign = 1 if sense == "maximize" else -1
    if field == "dual_bound":
        sign = -sign

    if symmetric:
        denominator = abs(value) + abs(reference)
    else:
        denominator = abs(reference)

    difference = sign * (value - reference)
    if denominator <= 1e-6:
        return (
            0.0
            if abs(difference) <= 1e-6
            else math.copysign(math.inf, difference)
        )
    return difference / denominator


def evaluate(
    experiment_dir: Path,
    instances_dir: Path,
    time_limit: float,
    num_cpu_threads: int = -1,
    save_solution: bool = True,
):
    """
    Run a candidate program on each input instance.
    Score outer timeouts as unsolved and continue. Other subprocess errors propagate.
    """

    if (experiment_dir / "report.json").exists() or (
        experiment_dir / "metrics.csv"
    ).exists():
        raise ValueError("Use a new directory for a completed experiment")

    # Check paths
    code_path = experiment_dir / "solve.py"
    if not code_path.exists():
        raise FileNotFoundError(f"solve.py not found in {experiment_dir}")
    if not check_modifications(code_path):
        raise ValueError("solve.py modifies protected code")
    instances = sorted(
        p
        for p in instances_dir.iterdir()
        if p.is_file() and p.name.lower().endswith(SUPPORTED_SUFFIXES)
    )
    if not instances:
        raise ValueError(f"No instances found in {instances_dir}")
    assert len({p.stem for p in instances}) == len(instances), (
        "Instance stems must be unique"
    )

    # Pass runtime configuration without forwarding unrelated credentials to candidate code.
    env = {
        name: value
        for name in (
            "PATH",
            "HOME",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_DEVICE_ORDER",
            "CUDA_HOME",
            "CUDA_PATH",
            "CUDA_MODULE_LOADING",
            "TMPDIR",
            "LANG",
            "LC_ALL",
        )
        if (value := os.environ.get(name)) is not None
    }
    if num_cpu_threads > 0:
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
        ):
            env[name] = str(num_cpu_threads)
    # Make the bundled feasibility checker available to candidate subprocesses.
    env["PYTHONPATH"] = (
        str(Path(__file__).resolve().parent)
        + os.pathsep
        + os.environ.get("PYTHONPATH", "")
    )

    # Run candidate solver on each instance. Allow extra time for subprocess execution through TIMEOUT_MULTIPLIER.
    for instance_path in instances:
        output_dir = experiment_dir / "artifacts" / instance_path.stem
        print(f"Running {instance_path.name}", flush=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / "metrics.json"
        for name in (
            "metrics_before_timeout.json",
            "solution.npz",
            "incumbents.csv",
        ):
            (output_dir / name).unlink(missing_ok=True)
        metrics_path.unlink(
            missing_ok=True
        )  # Only the current attempt can produce this result.
        with (
            (output_dir / "stdout.log").open("w") as stdout,
            (output_dir / "stderr.log").open("w") as stderr,
        ):
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(code_path),
                        "--instance-path",
                        str(instance_path),
                        "--output-dir",
                        str(output_dir),
                        "--time-limit",
                        str(time_limit),
                        "--num-cpu-threads",
                        str(num_cpu_threads),
                    ]
                    + ([] if save_solution else ["--no-save-solution"]),
                    stdout=stdout,
                    stderr=stderr,
                    env=env,
                    timeout=TIMEOUT_MULTIPLIER * time_limit,
                    check=True,
                )
            except subprocess.TimeoutExpired as error:
                print(error, file=stderr)
                if metrics_path.exists():
                    metrics_path.replace(
                        output_dir / "metrics_before_timeout.json"
                    )
                    print(
                        "Saved this attempt's metrics as metrics_before_timeout.json",
                        file=stderr,
                    )
                metrics_path.write_text(
                    json.dumps(
                        {
                            "status": "TimeLimit",
                            "failure": "Subprocess timeout",
                            "time_limit": time_limit,
                            "sense": None,
                            "objective_value": None,
                            "dual_bound": None,
                            "total_time": None,
                            "optimality_gap": None,
                            "symmetric_optimality_gap": None,
                            "time_to_best": None,
                        },
                        indent=2,
                    )
                )


def aggregate_metrics(
    experiment_dir: Path,
    instances_dir: Path,
    time_limit: float,
    baseline_dir: Path | None = None,
    experiment_name: str | None = None,
    experiment_description: str | None = None,
):
    """
    Add improvements to metrics.json and write metrics.csv and report.json.
    Average gaps and times over all instances, including infeasible and unsolved cases.
    Score improvements against baseline_dir, or zero for the baseline run itself.
    """
    instances = sorted(
        p
        for p in instances_dir.iterdir()
        if p.is_file() and p.name.lower().endswith(SUPPORTED_SUFFIXES)
    )

    results = {
        path.name: json.loads(
            (
                experiment_dir / "artifacts" / path.stem / "metrics.json"
            ).read_text()
        )
        for path in instances
    }
    baseline = results
    if baseline_dir is not None:
        baseline = {
            path.name: json.loads(
                (
                    baseline_dir / "artifacts" / path.stem / "metrics.json"
                ).read_text()
            )
            for path in instances
        }
    for name, result in results.items():
        for field, column in (
            ("objective_value", "objective_improvement"),
            ("dual_bound", "dual_bound_improvement"),
        ):
            result[column] = compute_improvement(
                result, baseline[name], field, symmetric=False
            )
            result[f"symmetric_{column}"] = compute_improvement(
                result, baseline[name], field
            )
    for path in instances:
        metrics_path = (
            experiment_dir / "artifacts" / path.stem / "metrics.json"
        )
        metrics_path.write_text(json.dumps(results[path.name], indent=2))
    results = pd.DataFrame(results).T
    results["objective_value"] = pd.to_numeric(results["objective_value"])

    feasible = results["status"].isin(["Optimal", "FeasibleFound"])
    infeasible = results["status"] == "Infeasible"

    # Store scored gaps and times so metrics.csv matches the report averages.
    for field in ("optimality_gap", "symmetric_optimality_gap"):
        gaps = pd.to_numeric(results[field]).where(feasible, math.inf)
        gaps.loc[infeasible] = 0.0
        results[field] = gaps.fillna(math.inf)

    best_times = pd.to_numeric(results["time_to_best"]).where(
        feasible, time_limit
    )
    best_times.loc[infeasible] = pd.to_numeric(
        results.loc[infeasible, "total_time"]
    )
    best_times = best_times.fillna(time_limit)
    results["time_to_best"] = best_times
    results.to_csv(experiment_dir / "metrics.csv")

    report = {
        "experiment_name": experiment_name,
        "experiment_description": experiment_description,
        "average_optimality_gap": results["optimality_gap"].mean(skipna=False),
        "average_objective_improvement": results["objective_improvement"].mean(
            skipna=False
        ),
        "average_dual_bound_improvement": results[
            "dual_bound_improvement"
        ].mean(skipna=False),
        "average_symmetric_optimality_gap": results[
            "symmetric_optimality_gap"
        ].mean(skipna=False),
        "average_symmetric_objective_improvement": results[
            "symmetric_objective_improvement"
        ].mean(skipna=False),
        "average_symmetric_dual_bound_improvement": results[
            "symmetric_dual_bound_improvement"
        ].mean(skipna=False),
        "average_time_to_best": best_times.mean(skipna=False),
        "num_instances": len(instances),
        "num_optimal": int((results["status"] == "Optimal").sum()),
        "num_feasible": int((feasible).sum()),
        "num_infeasible": int(infeasible.sum()),
        "completed_at": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ),
    }
    with (experiment_dir / "report.json").open("w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--instances-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--time-limit", type=float, required=True)
    parser.add_argument("--num-cpu-threads", type=int, default=-1)
    parser.add_argument("--experiment-name", type=str, required=True)
    parser.add_argument("--experiment-description", type=str, required=True)
    parser.add_argument(
        "--no-save-solution", dest="save_solution", action="store_false"
    )
    args = parser.parse_args()
    assert len(args.experiment_name) <= EXPERIMENT_NAME_MAX_LENGTH
    assert (
        len(args.experiment_description) <= EXPERIMENT_DESCRIPTION_MAX_LENGTH
    )
    evaluate(
        args.experiment_dir,
        args.instances_dir,
        args.time_limit,
        args.num_cpu_threads,
        args.save_solution,
    )
    aggregate_metrics(
        args.experiment_dir,
        args.instances_dir,
        args.time_limit,
        baseline_dir=args.baseline_dir,
        experiment_name=args.experiment_name,
        experiment_description=args.experiment_description,
    )
