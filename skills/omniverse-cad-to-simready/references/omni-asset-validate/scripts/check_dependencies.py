#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))

from script_utils import asset_validator_dependency_check, emit_json_report


SKILL = "omni-asset-validate"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check portable Asset Validator dependencies.")
    parser.add_argument("--report", type=Path, help="Write dependency check JSON to this path.")
    args = parser.parse_args(argv)
    payload = asset_validator_dependency_check(SKILL)
    emit_json_report(payload, args.report)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
