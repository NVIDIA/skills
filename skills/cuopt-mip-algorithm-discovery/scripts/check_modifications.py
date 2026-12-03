# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path


def protected_source(path):
    source = Path(path).read_bytes()
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    editable = {"solve"}
    for node in reversed(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name in editable:
            start = min(
                [node.lineno] + [d.lineno for d in node.decorator_list]
            )
            node.body = []
            lines[start - 1 : node.end_lineno] = [
                f"<editable {ast.dump(node)}>\n".encode()
            ]
    return b"".join(lines)


def check_modifications(path) -> bool:
    """
    Check whether the code at the given path differs from solve.py only within
    the solve function, defined exactly once at the same position as in solve.py.
    """
    return protected_source(path) == protected_source(
        Path(__file__).with_name("solve.py")
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-path", type=Path, required=True)
    args = parser.parse_args()
    print(check_modifications(args.code_path))
