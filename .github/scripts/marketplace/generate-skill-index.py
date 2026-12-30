#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the Fern skill index from the published catalog metadata."""

from __future__ import annotations

import html
import json
import re
import textwrap
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import quote

MARKETPLACE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MARKETPLACE_DIR.parents[2]
METADATA_PATH = MARKETPLACE_DIR / "metadata.json"
OUTPUT_PATH = REPO_ROOT / "docs" / "skill-index.mdx"
DESCRIPTION_LIMIT = 180


def short_description(description: str) -> str:
    """Use the first sentence, shortening long descriptions at a word boundary."""
    description = " ".join(description.split())
    for match in re.finditer(r"[.!?](?=\s|$)", description):
        prefix = description[:match.end()]
        # Do not treat e.g., i.e., U.S., or vs. as sentence boundaries.
        if re.search(r"(?:\b(?:[A-Za-z]\.){2,}|\b(?:vs|Dr|Mr|Ms|Mrs)\.)$", prefix):
            continue
        description = prefix
        break
    return textwrap.shorten(description, width=DESCRIPTION_LIMIT, placeholder="…")


def mdx_text(value: str) -> str:
    """Escape catalog text so it cannot be interpreted as Markdown or MDX."""
    value = re.sub(r"([\\`*_\[\]~#])", r"\\\1", value)
    return html.escape(value, quote=False).replace("{", "&#123;").replace("}", "&#125;")


def build_index(metadata: dict, repo_root: Path = REPO_ROOT) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for skill in metadata["skills"]:
        path = PurePosixPath(skill["path"])
        if (
            len(path.parts) < 2
            or path.parts[0] != "skills"
            or ".." in path.parts
            or not (repo_root / path / "SKILL.md").is_file()
        ):
            raise ValueError(f"No published SKILL.md for {skill['path']}")
        groups[skill["metadata"]["product.primary"]].append(skill)

    lines = [
        "---",
        'title: "Skill Index"',
        'description: "Browse published NVIDIA agent skills by product."',
        "---",
        "",
        "Browse skills by product, then open the linked SKILL.md for full details.",
    ]
    for product in sorted(groups, key=lambda product: (product.casefold(), product)):
        lines.extend(["", f"## {mdx_text(product)}", ""])
        for skill in sorted(groups[product], key=lambda entry: entry["name"]):
            path = quote(skill["path"], safe="/")
            url = f"https://github.com/NVIDIA/skills/blob/main/{path}/SKILL.md"
            description = mdx_text(short_description(skill["description"]))
            lines.append(f"- [{mdx_text(skill['name'])}]({url}): {description}")

    return "\n".join(lines) + "\n"


def main() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    OUTPUT_PATH.write_text(build_index(metadata), encoding="utf-8")


if __name__ == "__main__":
    main()
