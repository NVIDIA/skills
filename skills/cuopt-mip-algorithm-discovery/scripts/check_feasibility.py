# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check aligned solution arrays against the original MIP model without solving."""

import math

import numpy as np
from cuopt.linear_programming import Read
from scipy.sparse import csr_matrix

MIP_ABSOLUTE_TOLERANCE = 1e-5
MIP_RELATIVE_TOLERANCE = 1e-11
MIP_INTEGRALITY_TOLERANCE = 1e-5
OBJECTIVE_TOLERANCE = 1e-6
OBJECTIVE_RELATIVE_TOLERANCE = 1e-9


def validate_mip_model(model):
    """Reject continuous and quadratic models; this harness supports linear MIPs only."""
    if not np.isin(
        model.get_variable_types().astype(str, copy=False), ["I", "S"]
    ).any():
        raise ValueError("Only MIP models are supported")
    if (
        model.get_quadratic_constraints()
        or model.get_quadratic_objective_values().size
    ):
        raise ValueError("Only linear MIP models are supported")


def is_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@np.errstate(over="ignore", invalid="ignore")
def check_feasibility(
    instance_path,
    names,
    values,
    objective_value,
    mip_absolute_tolerance=MIP_ABSOLUTE_TOLERANCE,
    mip_relative_tolerance=MIP_RELATIVE_TOLERANCE,
    mip_integrality_tolerance=MIP_INTEGRALITY_TOLERANCE,
    objective_tolerance=OBJECTIVE_TOLERANCE,
    objective_relative_tolerance=OBJECTIVE_RELATIVE_TOLERANCE,
):
    """Check aligned name/value arrays and a reported objective against the original MIP.

    Names must be unique Unicode strings and values finite real numbers in 1-D NumPy arrays.
    Any variable order is accepted. Read the original instance independently of the candidate solve.

    Allow small transformation errors using MIP tolerances, independently of
    solver tuning. Variable bounds and objective agreement are checked separately.
    Rows use the MIP absolute and relative tolerances. Variable bounds and
    integrality use the MIP integrality tolerance.
    Objective agreement uses abs_tol + rel_tol * max(abs(reported), abs(recomputed)).
    """
    model = Read(str(instance_path))
    validate_mip_model(model)
    recovered_names = names
    names = model.get_variable_names()
    costs = model.get_objective_coefficients()
    original_order = np.argsort(names)
    sorted_names = names[original_order]
    if len(names) != len(costs) or np.any(
        sorted_names[1:] == sorted_names[:-1]
    ):
        raise ValueError("Model must have unique variable names")
    if not isinstance(recovered_names, np.ndarray) or not isinstance(
        values, np.ndarray
    ):
        raise ValueError("Variable names and values must be NumPy arrays")
    if (
        recovered_names.ndim != 1
        or values.ndim != 1
        or recovered_names.shape != values.shape
    ):
        raise ValueError(
            "Variable names and values must be aligned 1-D arrays"
        )
    if recovered_names.dtype.kind != "U" or values.dtype.kind not in "iuf":
        raise ValueError(
            "Variable names must be strings and values must be real numbers, excluding booleans"
        )
    values = values.astype(np.float64, copy=False)
    violations = []
    invalid = ~np.isfinite(values)
    if invalid.any():
        violations.append(
            {
                "type": "invalid_variable_values",
                "names": recovered_names[invalid].tolist(),
            }
        )
    if np.array_equal(recovered_names, names):
        x = values
    else:
        recovered_order = np.argsort(recovered_names)
        sorted_recovered = recovered_names[recovered_order]
        duplicates = sorted_recovered[1:][
            sorted_recovered[1:] == sorted_recovered[:-1]
        ]
        if duplicates.size:
            violations.append(
                {
                    "type": "duplicate_variables",
                    "names": np.unique(duplicates).tolist(),
                }
            )
        if not np.array_equal(sorted_names, sorted_recovered):
            missing = np.setdiff1d(sorted_names, sorted_recovered)
            unknown = np.setdiff1d(sorted_recovered, sorted_names)
            if missing.size:
                violations.append(
                    {"type": "missing_variables", "names": missing.tolist()}
                )
            if unknown.size:
                violations.append(
                    {"type": "unknown_variables", "names": unknown.tolist()}
                )
        if not violations:
            x = np.empty_like(values)
            x[original_order] = values[recovered_order]
    result = {"feasible": False, "valid": False, "violations": violations}
    if violations:
        return result

    types = model.get_variable_types().astype(str, copy=False)
    if len(types) != len(x) or not np.isin(types, ["C", "I", "S"]).all():
        raise ValueError("Unsupported or missing cuOpt variable types")
    lower = model.get_variable_lower_bounds()
    upper = model.get_variable_upper_bounds()

    def check_bounds(
        kind,
        names,
        values,
        lower,
        upper,
        absolute_tolerance,
        row_relative_tolerance=0.0,
        semi=None,
    ):
        values, lower, upper = map(np.asarray, (values, lower, upper))
        if not (values.shape == lower.shape == upper.shape == (len(names),)):
            raise ValueError(f"Incomplete {kind} data")
        if np.isnan(lower).any() or np.isnan(upper).any():
            raise ValueError(f"NaN {kind} bounds")
        excess = np.maximum(0.0, np.maximum(lower - values, values - upper))
        if semi is not None:
            excess[semi] = np.minimum(excess[semi], np.abs(values[semi]))
        bound_scale = np.maximum(
            np.where(np.isfinite(lower), np.abs(lower), 0.0),
            np.where(np.isfinite(upper), np.abs(upper), 0.0),
        )
        limits = absolute_tolerance + row_relative_tolerance * bound_scale
        failed = (excess > limits) | ~np.isfinite(values)
        for i in np.flatnonzero(failed):
            if not np.isfinite(values[i]):
                violations.append(
                    {
                        "type": kind,
                        "name": str(names[i]),
                        "error": "nonfinite activity",
                    }
                )
                continue
            violations.append(
                {
                    "type": kind,
                    "name": str(names[i]),
                    "value": float(values[i]),
                    "lower": float(lower[i])
                    if np.isfinite(lower[i])
                    else None,
                    "upper": float(upper[i])
                    if np.isfinite(upper[i])
                    else None,
                    "violation": float(excess[i])
                    if np.isfinite(excess[i])
                    else None,
                }
            )

    check_bounds(
        "variable_bound",
        names,
        x,
        lower,
        upper,
        semi=(types == "S"),
        absolute_tolerance=mip_integrality_tolerance,
    )
    integers = np.flatnonzero(types == "I")
    integer_error = np.abs(x[integers] - np.rint(x[integers]))
    for j in np.flatnonzero(integer_error > mip_integrality_tolerance):
        i = integers[j]
        violations.append(
            {
                "type": "integrality",
                "name": names[i],
                "value": float(x[i]),
                "violation": float(integer_error[j]),
            }
        )

    row_lower = model.get_constraint_lower_bounds()
    row_upper = model.get_constraint_upper_bounds()
    matrix = csr_matrix(
        (
            model.get_constraint_matrix_values(),
            model.get_constraint_matrix_indices(),
            model.get_constraint_matrix_offsets(),
        ),
        shape=(len(row_lower), len(x)),
    )
    check_bounds(
        "constraint",
        model.get_row_names(),
        matrix @ x,
        row_lower,
        row_upper,
        absolute_tolerance=mip_absolute_tolerance,
        row_relative_tolerance=mip_relative_tolerance,
    )

    objective = model.get_objective_offset() + float(costs @ x)
    if not math.isfinite(objective):
        raise ValueError("Objective evaluation overflowed")
    result.update(
        feasible=not violations,
        objective_value=objective,
        num_variables=len(x),
        num_constraints=len(row_lower),
    )
    reported = objective_value
    if not is_finite_number(reported):
        violations.append({"type": "invalid_objective_value"})
        return result
    error = abs(reported - objective)
    # Scale the comparison to avoid overflow for large, finite objectives.
    scale = max(abs(reported), abs(objective)) or 1.0
    scaled_error = (
        error / scale
        if math.isfinite(error)
        else abs(reported / scale - objective / scale)
    )
    if (
        scaled_error
        > objective_tolerance / scale + objective_relative_tolerance
    ):
        violations.append(
            {
                "type": "objective_mismatch",
                "reported": reported,
                "recomputed": objective,
                "violation": error if math.isfinite(error) else None,
            }
        )
    result["valid"] = not violations
    return result
