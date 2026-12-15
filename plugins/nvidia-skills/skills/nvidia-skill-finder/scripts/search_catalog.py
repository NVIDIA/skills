"""Search the official NVIDIA skills index without sending user queries to the server."""

import argparse
import http.client
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

HOST = "raw.githubusercontent.com"
INDEX = "/NVIDIA/skills/main/.github/scripts/marketplace/metadata.json"
MAX_BYTES = 8 * 1024 * 1024
STOP = set("a an and are as at be by can do for from how i in into is it my "
           "nvidia of on or skill skills the this to use using with".split())


def terms(text):
    # Keep model/product identifiers whole as well as their component words.
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    words = re.findall(r"[a-z0-9]+", (text + " " + split).lower())
    words.extend(w.replace("-", "") for w in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", text.lower()))
    return {w for w in words if len(w) > 1 and w not in STOP}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def product_terms(product, rows):
    # A mixed-case product can end in a useful acronym. A lowercase fragment of
    # its brand name is not an alias. Recover published casing for lowercase input.
    names = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", product.lower())) - STOP
    if not names:
        return set()
    aliases = {name.replace("-", "") for name in names}
    spellings = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, names)), re.IGNORECASE)
    for row in rows:
        for spelling in spellings.findall(row["name"] + " " + row["description"]):
            suffix = re.search(r"[a-z]([A-Z]{3,})$", spelling)
            if suffix:
                aliases.add(suffix.group(1).lower())
    return aliases


def read_index(snapshot):
    from_disk = snapshot is not None and snapshot.exists()
    if from_disk:
        with snapshot.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    else:
        request = Request("https://" + HOST + INDEX, headers={"User-Agent": "NVIDIA-Skill-Finder"})
        with build_opener(NoRedirect()).open(request, timeout=15) as response:
            raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("catalog exceeds size limit")
    catalog = json.loads(raw)
    rows = catalog.get("skills") if isinstance(catalog, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("catalog has no skill inventory")
    for row in rows:
        if (not isinstance(row, dict)
                or not isinstance(row.get("name"), str)
                or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", row["name"])
                or not isinstance(row.get("description"), str) or not row["description"].strip()):
            raise ValueError("catalog contains an invalid skill record")
    if snapshot is not None and not from_disk:
        # Keep refinements local. Readers only see a complete, validated snapshot.
        with tempfile.NamedTemporaryFile(dir=snapshot.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                tmp.write(raw)
                tmp.close()  # Windows requires the file to be closed before replacement.
                os.replace(temporary, snapshot)
            finally:
                temporary.unlink(missing_ok=True)
    return rows


def search(rows, query, product):
    fields = []
    frequency = Counter()
    for row in rows:
        meta = row.get("metadata") or {}
        if not isinstance(meta, dict):
            raise ValueError("invalid skill metadata")
        tags = " ".join(str(meta.get(k, "")) for k in (
            "product.primary", "catalog.subdomain", "classification.category.primary",
            "discovery.activity_tags"))
        parts = [terms(row["name"]), terms(tags), terms(row["description"])]
        fields.append(parts)
        frequency.update(query.intersection(set.union(*parts)))

    ranked = []
    for row, parts in zip(rows, fields):
        vocabulary = set.union(*parts)
        if row["name"] == "nvidia-skill-finder" or (product and not product & vocabulary):
            continue
        weights = {}
        for part, weight in zip(parts, (3, 2, 1)):
            for term in query.intersection(part):
                weights.setdefault(term, weight)
        if weights:
            score = sum(weight * (1 + math.log((len(rows) + 1) / (frequency[term] + 1)))
                        for term, weight in sorted(weights.items()))
            ranked.append((score, row))
    ranked.sort(key=lambda item: (-item[0], item[1]["name"]))
    matches = []
    for score, row in ranked[:6]:
        # Avoid padding a strong shortlist with incidental single-word hits.
        if score < ranked[0][0] / 2:
            break
        description = " ".join(row["description"].split())
        matches.append({"name": row["name"], "description":
                        description if len(description) <= 240 else description[:237] + "..."})
    return {"searched": len(rows), "matches": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+", help="product and workflow keywords")
    parser.add_argument("--product", help="limit candidates to this product or its supplied aliases")
    parser.add_argument("--catalog-file", type=Path,
                        help="reuse a snapshot in a private scratch directory for this request")
    args = parser.parse_args()
    query = terms(" ".join(args.query))
    if not query:
        parser.error("supply a product or workflow keyword")
    try:
        rows = read_index(args.catalog_file)
        product = product_terms(args.product, rows) if args.product else set()
        result = search(rows, query, product)
    except (OSError, ValueError, http.client.HTTPException) as error:
        print(f"Catalog lookup unavailable: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
