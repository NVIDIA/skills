# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Solve one linear MIP instance using cuOpt.
Only modify the solve function, keep everything else unchanged.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from cuopt.linear_programming import Read, Solve, SolverSettings
from cuopt.linear_programming.data_model import DataModel
from cuopt.linear_programming.internals import GetSolutionCallback

from check_feasibility import check_feasibility, validate_mip_model


def solve(
    model: DataModel, time_limit: float, num_cpu_threads: int = -1
) -> tuple:
    """
    Solve the model and return (status, names, values, objective_value, dual_bound, incumbents_log) in the original model's terms.
    """

    start = time.perf_counter()
    settings = SolverSettings()
    # cuOpt may overrun its time limit; keep a few seconds margin
    cuopt_time_margin = 3
    settings.set_parameter(
        "time_limit", max(0, time_limit - cuopt_time_margin)
    )
    settings.set_parameter("num_cpu_threads", num_cpu_threads)
    incumbents_log = []

    class IncumbentCallback(GetSolutionCallback):
        def get_solution(
            self, _solution, solution_cost, solution_bound, _user_data
        ):
            incumbents_log.append(
                (
                    time.perf_counter() - start,
                    float(solution_cost[0]),
                    float(solution_bound[0]),
                )
            )

    callback = IncumbentCallback()
    settings.set_mip_callback(callback, None)
    solution = Solve(model, settings)
    return (
        str(solution.get_termination_reason()),
        model.get_variable_names(),
        solution.get_primal_solution(),
        solution.get_primal_objective(),
        solution.get_milp_stats()["solution_bound"],
        incumbents_log,
    )


def compute_optimality_gap(
    objective_value: float, dual_bound: float, symmetric: bool = True
) -> float:
    """Divide the absolute gap by both magnitudes, or by the incumbent magnitude when symmetric=False."""
    if dual_bound is None:
        return math.inf
    if symmetric:
        denominator = abs(objective_value) + abs(dual_bound)
    else:
        denominator = abs(objective_value)

    difference = abs(objective_value - dual_bound)
    if denominator <= 1e-6:
        return 0.0 if difference <= 1e-6 else math.inf
    gap = difference / denominator
    return math.inf if math.isnan(gap) else gap


def run(
    instance_path: Path,
    output_dir: Path,
    time_limit: float,
    num_cpu_threads: int = -1,
    save_solution: bool = True,
):
    """Solve, then validate the solution against the original instance.
    Write metrics.json for solver outcomes; save solution artifacts only after validation succeeds.
    Write solution.npz only if save_solution is set.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model = Read(str(instance_path))
    validate_mip_model(model)
    sense = "maximize" if model.get_sense() else "minimize"

    start = time.perf_counter()
    status, names, values, objective_value, dual_bound, incumbents_log = solve(
        model, time_limit, num_cpu_threads
    )
    total_time = time.perf_counter() - start
    metrics = {
        "status": status,
        "sense": sense,
        "objective_value": None,
        "dual_bound": None,
        "optimality_gap": None,
        "symmetric_optimality_gap": None,
        "time_to_best": None,
        "total_time": total_time,
        "time_limit": time_limit,
    }

    if status in {"Optimal", "FeasibleFound"}:
        check = check_feasibility(
            instance_path, names, values, objective_value
        )
        if not check["valid"]:
            raise ValueError(f"Invalid solution: {check['violations']}")
        metrics["objective_value"] = objective_value
        metrics["dual_bound"] = dual_bound
        log = pd.DataFrame(
            incumbents_log + [(total_time, objective_value, dual_bound)],
            columns=["time", "objective_value", "dual_bound"],
        )
        for field, symmetric in (
            ("optimality_gap", False),
            ("symmetric_optimality_gap", True),
        ):
            metrics[field] = compute_optimality_gap(
                objective_value, dual_bound, symmetric=symmetric
            )
            log[field] = [
                compute_optimality_gap(objective, bound, symmetric=symmetric)
                for objective, bound in zip(
                    log["objective_value"], log["dual_bound"]
                )
            ]
        log.to_csv(output_dir / "incumbents.csv", index=False)
        reached = np.isclose(
            log["objective_value"], objective_value, rtol=1e-9, atol=1e-6
        )
        metrics["time_to_best"] = float(log["time"][reached].iloc[0])
        if save_solution:
            np.savez(
                output_dir / "solution.npz",
                variable_names=names,
                variable_values=values,
            )

    if total_time > time_limit:
        print(f"Time limit exceeded: {total_time} > {time_limit}", flush=True)
        metrics["status"] = "TimeLimit"
    with (output_dir / "metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance-path", type=Path, required=True)
    parser.add_argument(
        "--output_dir", "--output-dir", type=Path, required=True
    )
    parser.add_argument("--time-limit", type=float, required=True)
    parser.add_argument("--num-cpu-threads", type=int, default=-1)
    parser.add_argument(
        "--no-save-solution", dest="save_solution", action="store_false"
    )
    args = parser.parse_args()
    run(
        args.instance_path,
        args.output_dir,
        args.time_limit,
        args.num_cpu_threads,
        args.save_solution,
    )
