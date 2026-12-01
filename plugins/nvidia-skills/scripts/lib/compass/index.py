# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Field-weighted BM25 over the pinned skill catalog (build plan package L2-T1), prebuilt at build time.

Two corpus forms, both written by ``tools/compass/build_corpus.py``:

``compass-corpus/1`` (source corpus, build time only, never shipped): one record per skill with ``id``, ``name``,
``description``, optional ``triggers`` and ``tags``, the ``SKILL.md`` ``body`` text, ``path`` and ``sha256``.
The index and the routers are built from it.

``compass-corpus/2`` (``data/corpus.json.gz``, shipped): the same records trimmed to what the plugin reads at run
time, ``id``, ``name``, ``description``, optional ``tags``, ``path`` and ``sha256`` (``SHIPPED_KEYS``), never a
body. Both carry ``digest``, the sha256 of the canonical JSON of their records (``corpus_digest``).

The index is built once from the source corpus (``Index.build``) and shipped as ``data/gate-index.json.gz``
(``index_file_bytes``); it records the shipped corpus's digest, so ``tools/compass/build_corpus.py --check`` can
prove it matches both files. At run time ``load`` reads that file; nothing rebuilds the index, reads a body or
writes a cache.

Scoring. Three fields with fixed weights (``FIELD_WEIGHTS``): ``name``,
``desc`` (description, triggers and tags joined) and ``body``. Each field has
its own length normalization against that field's average length; the idf of
a term is corpus wide (a document counts once if the term is in any field).
score(q, d) = sum over query terms t of idf(t) * sum over fields f of
w_f * tf_f(k1 + 1) / (tf_f + k1 (1 - b + b len_f / avg_f)), with
k1 = 1.2 and b = 0.75. Scores are raw (not rank fused), so a caller can apply
an absolute threshold and a relative cutoff.

Tokenizer (``tokenize``). Lowercase; split on every character outside
[a-z0-9]; drop tokens of one character and the words in ``STOPWORDS``.
Library names such as ``cuopt``, ``cudf`` or ``cugraph`` are single
alphanumeric runs and stay intact; ``cuda-q`` becomes ``cuda`` (``q`` is one
character), ``@cudaq.kernel`` becomes ``cudaq`` and ``kernel``.

Postings are stored per term as one space-separated string of integer
quadruples ``doc tf_name tf_desc tf_body ...`` and decoded on first use in
``search``, so loading the file creates one string per term instead of
about 200,000 small lists.

Public API:
    STOPWORDS, FIELD_WEIGHTS, K1, B, SOURCE_SCHEMA, CORPUS_SCHEMA, INDEX_SCHEMA, SHIPPED_KEYS
    CorpusError                      raised for a malformed corpus or index file.
    tokenize(text) -> list[str]
    corpus_digest(skills) -> str     sha256 hex over the canonical JSON of the records.
    validate_source(corpus) -> None  a compass-corpus/1 source corpus: shape, sorted ids, digest.
    validate_corpus(corpus) -> None  a compass-corpus/2 shipped corpus: shape, no other keys, sorted ids, digest.
    trim(source) -> dict             the shipped corpus of a source corpus.
    load_corpus(path) -> dict        read and validate a shipped corpus.
    load_source(path) -> dict        read and validate a source corpus.
    index_file_bytes(source) -> bytes  the shipped gzip index file, built from a source corpus.
    load(index_path) -> Index        the shipped index, read once per process; the entry point for the gate.
    class Index
        Index.build(source) -> Index
        Index.from_dict(data) -> Index
        .search(query, k=3) -> list[dict]
            hits sorted by score desc then id, each
            {"id", "name", "path", "score", "matched"} where ``matched`` is the
            ordered list of distinct query tokens found in that skill.
        .corpus_digest, .source_digest, .ids, .meta(skill_id) -> {"name", "path"}, len(index)

Standard library only.
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
import re
import threading
import zlib
from pathlib import Path

SOURCE_SCHEMA = "compass-corpus/1"
CORPUS_SCHEMA = "compass-corpus/2"
INDEX_SCHEMA = "compass-index/3"

K1 = 1.2
B = 0.75
FIELD_WEIGHTS = {"name": 3.0, "desc": 2.0, "body": 1.0}
FIELDS = ("name", "desc", "body")

STOPWORDS = frozenset(
    "a an and are as at be been by can could do does for from has have how i if in into is it its "
    "me my of on or our please should that the their then there these this to use using want we "
    "what when which will with would you your".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SOURCE_KEYS = ("id", "name", "description", "body", "path", "sha256")
_SHIPPED_REQUIRED = ("id", "name", "description", "path", "sha256")
SHIPPED_KEYS = ("id", "name", "description", "tags", "path", "sha256")
_OPTIONAL_LIST_KEYS = ("triggers", "tags")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class CorpusError(ValueError):
    """The corpus or the index file is malformed."""


# ---------------------------------------------------------------- tokenizer

def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop one-character tokens and stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


# ---------------------------------------------------------------- corpus

def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def corpus_json_bytes(raw: bytes) -> bytes:
    """JSON bytes of a corpus or index file; a gzip file (magic 1f 8b) is decompressed."""
    if raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as exc:
            raise CorpusError(f"gzip file is corrupt: {exc}") from exc
    return raw


def corpus_digest(skills: list[dict]) -> str:
    """sha256 hex of the canonical JSON of the skill records, in list order."""
    return hashlib.sha256(_canonical(skills)).hexdigest()


def _validate(corpus, schema: str, required: tuple, allowed: tuple | None) -> None:
    if not isinstance(corpus, dict):
        raise CorpusError("corpus is not a JSON object")
    if corpus.get("schema") != schema:
        raise CorpusError(f"corpus schema {corpus.get('schema')!r} is not {schema!r}")
    source = corpus.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("commit"), str) or not source["commit"]:
        raise CorpusError("corpus.source.commit is missing")
    skills = corpus.get("skills")
    if not isinstance(skills, list) or not skills:
        raise CorpusError("corpus.skills is missing or empty")
    ids = []
    for i, rec in enumerate(skills):
        if not isinstance(rec, dict):
            raise CorpusError(f"skills[{i}] is not an object")
        for key in required:
            if not isinstance(rec.get(key), str):
                raise CorpusError(f"skills[{i}].{key} is missing or not a string")
        if allowed is not None and set(rec) - set(allowed):
            raise CorpusError(f"skills[{i}] has keys the shipped corpus never holds: {sorted(set(rec) - set(allowed))}")
        for key in _OPTIONAL_LIST_KEYS:
            if key in rec and not (isinstance(rec[key], list) and all(isinstance(x, str) for x in rec[key])):
                raise CorpusError(f"skills[{i}].{key} is not a list of strings")
        if not _SHA256_RE.fullmatch(rec["sha256"]):
            raise CorpusError(f"skills[{i}].sha256 is not a sha256 hex digest")
        if rec["path"] != f"{rec['id']}/SKILL.md":
            raise CorpusError(f"skills[{i}].path {rec['path']!r} is not '<id>/SKILL.md'")
        ids.append(rec["id"])
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise CorpusError("corpus.skills is not sorted by unique id")
    if corpus.get("skill_count") != len(skills):
        raise CorpusError(f"corpus.skill_count {corpus.get('skill_count')!r} is not {len(skills)}")
    expected = corpus_digest(skills)
    if corpus.get("digest") != expected:
        raise CorpusError(f"corpus.digest {corpus.get('digest')!r} does not match the records ({expected})")


def validate_source(corpus) -> None:
    """A ``compass-corpus/1`` source corpus (with bodies; build time only)."""
    _validate(corpus, SOURCE_SCHEMA, _SOURCE_KEYS, None)


def validate_corpus(corpus) -> None:
    """A ``compass-corpus/2`` shipped corpus: only ``SHIPPED_KEYS``, so a body can never ship."""
    _validate(corpus, CORPUS_SCHEMA, _SHIPPED_REQUIRED, SHIPPED_KEYS)


def trim(source: dict) -> dict:
    """The shipped corpus of a source corpus: the same skills with only ``SHIPPED_KEYS``."""
    validate_source(source)
    skills = [{k: rec[k] for k in SHIPPED_KEYS if k in rec} for rec in source["skills"]]
    corpus = {"schema": CORPUS_SCHEMA, "source": source["source"], "skill_count": len(skills),
              "digest": corpus_digest(skills), "skills": skills}
    validate_corpus(corpus)
    return corpus


def _read_json(path) -> dict:
    try:
        return json.loads(corpus_json_bytes(Path(path).read_bytes()).decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise CorpusError(f"cannot read {path}: {exc}") from exc


def load_corpus(path: Path | str) -> dict:
    corpus = _read_json(path)
    validate_corpus(corpus)
    return corpus


def load_source(path: Path | str) -> dict:
    corpus = _read_json(path)
    validate_source(corpus)
    return corpus


def _field_texts(rec: dict) -> dict[str, str]:
    """Field text per record. The folder id joins the name field when the frontmatter name differs."""
    name = rec["name"] if rec["name"] == rec["id"] else f"{rec['name']} {rec['id']}"
    desc_parts = [rec["description"]] + list(rec.get("triggers", ())) + list(rec.get("tags", ()))
    return {"name": name, "desc": " ".join(desc_parts), "body": rec["body"]}


# ---------------------------------------------------------------- postings encoding

def _encode_rows(rows) -> str:
    """``[[doc, tf_name, tf_desc, tf_body], ...]`` as ``"doc tf tf tf doc tf tf tf"``; strings pass through."""
    if isinstance(rows, str):
        return rows
    return " ".join(str(v) for row in rows for v in row)


def _decode_rows(text: str, n_docs: int) -> list[list[int]]:
    """Inverse of ``_encode_rows``; raises CorpusError on a malformed string or an out-of-range doc."""
    try:
        values = [int(v) for v in text.split()]
    except ValueError as exc:
        raise CorpusError("index posting is not integers") from exc
    if not values or len(values) % 4:
        raise CorpusError("index posting has a partial row")
    rows = [values[i:i + 4] for i in range(0, len(values), 4)]
    if any(not 0 <= row[0] < n_docs or min(row[1:]) < 0 for row in rows):
        raise CorpusError("index posting is out of range")
    return rows


def _params() -> dict:
    return {"k1": K1, "b": B, "weights": [FIELD_WEIGHTS[f] for f in FIELDS], "stopwords": sorted(STOPWORDS)}


# ---------------------------------------------------------------- index

class Index:
    """BM25 index over one catalog. Build with ``Index.build`` (build time) or read with ``load`` / ``from_dict``."""

    def __init__(self, corpus_digest: str, source_digest: str, ids: list[str], names: list[str], paths: list[str],
                 lengths: list[list[int]], avg: list[float], postings: dict):
        self.corpus_digest = corpus_digest  # digest of the shipped (trimmed) corpus
        self.source_digest = source_digest  # digest of the source corpus it was built from
        self.ids = ids
        self._names = names
        self._paths = paths
        self._lengths = lengths            # per doc: [len_name, len_desc, len_body]
        self._avg = avg                    # per field average length
        self._postings = postings          # term -> [[doc_idx, tf_name, tf_desc, tf_body], ...] or encoded str
        self._n = len(ids)
        self._pos = {skill_id: i for i, skill_id in enumerate(ids)}

    def __len__(self) -> int:
        return self._n

    def meta(self, skill_id: str) -> dict:
        i = self._pos[skill_id]
        return {"name": self._names[i], "path": self._paths[i]}

    # ---- construction (build time)

    @classmethod
    def build(cls, source: dict) -> "Index":
        """The index of a source corpus (``compass-corpus/1``, with bodies)."""
        validate_source(source)
        skills = source["skills"]
        ids, names, paths, lengths = [], [], [], []
        postings: dict[str, dict[int, list[int]]] = collections.defaultdict(dict)
        totals = [0, 0, 0]
        for i, rec in enumerate(skills):
            ids.append(rec["id"])
            names.append(rec["name"])
            paths.append(rec["path"])
            doc_len = [0, 0, 0]
            texts = _field_texts(rec)
            for f_idx, field in enumerate(FIELDS):
                counts = collections.Counter(tokenize(texts[field]))
                doc_len[f_idx] = sum(counts.values())
                for term, tf in counts.items():
                    row = postings[term].setdefault(i, [i, 0, 0, 0])
                    row[1 + f_idx] = tf
            lengths.append(doc_len)
            for f_idx in range(3):
                totals[f_idx] += doc_len[f_idx]
        n = max(1, len(skills))
        avg = [max(1.0, totals[f] / n) for f in range(3)]
        sorted_postings = {term: [rows[d] for d in sorted(rows)] for term, rows in sorted(postings.items())}
        return cls(trim(source)["digest"], source["digest"], ids, names, paths, lengths, avg, sorted_postings)

    def to_dict(self) -> dict:
        return {
            "schema": INDEX_SCHEMA,
            "corpus_digest": self.corpus_digest,
            "source_digest": self.source_digest,
            "params": _params(),
            "ids": self.ids,
            "names": self._names,
            "paths": self._paths,
            "lengths": self._lengths,
            "avg": self._avg,
            "postings": {term: _encode_rows(rows) for term, rows in self._postings.items()},
        }

    @classmethod
    def from_dict(cls, data) -> "Index":
        """An index from its JSON form; raises CorpusError if it is malformed or built with other parameters."""
        if not isinstance(data, dict) or data.get("schema") != INDEX_SCHEMA:
            raise CorpusError("index file has the wrong schema")
        if data.get("params") != _params():
            raise CorpusError("index file was built with other parameters")
        try:
            ids, names, paths = data["ids"], data["names"], data["paths"]
            lengths, avg, postings = data["lengths"], data["avg"], data["postings"]
            if not (len(ids) == len(names) == len(paths) == len(lengths)) or len(avg) != 3:
                raise CorpusError("index file arrays have inconsistent lengths")
            if not isinstance(postings, dict) or not all(isinstance(v, str) for v in postings.values()):
                raise CorpusError("index file postings are not encoded strings")
            for key in ("corpus_digest", "source_digest"):
                if not (isinstance(data[key], str) and _SHA256_RE.fullmatch(data[key])):
                    raise CorpusError(f"index file {key} is malformed")
        except (KeyError, TypeError) as exc:
            raise CorpusError(f"index file is missing fields: {exc}") from exc
        return cls(data["corpus_digest"], data["source_digest"], ids, names, paths, lengths, avg, postings)

    def _rows(self, term: str):
        """Posting rows of ``term``, decoding (and keeping) the stored string form on first use."""
        rows = self._postings.get(term)
        if isinstance(rows, str):
            rows = _decode_rows(rows, self._n)
            self._postings[term] = rows
        return rows

    # ---- search

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Top ``k`` skills for ``query`` with raw BM25 scores and the matched query tokens.

        Ties are broken by id so the result is deterministic. Skills with no
        matching term are never returned, so the list may be shorter than ``k``.
        """
        if k <= 0 or self._n == 0:
            return []
        terms = list(dict.fromkeys(tokenize(query)))
        scores: dict[int, float] = collections.defaultdict(float)
        matched: dict[int, list[str]] = collections.defaultdict(list)
        weights = [FIELD_WEIGHTS[f] for f in FIELDS]
        avg = self._avg
        for term in terms:
            rows = self._rows(term)
            if not rows:
                continue
            df = len(rows)
            idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
            for doc, tf_name, tf_desc, tf_body in rows:
                doc_len = self._lengths[doc]
                total = 0.0
                for f_idx, tf in enumerate((tf_name, tf_desc, tf_body)):
                    if tf:
                        norm = K1 * (1.0 - B + B * doc_len[f_idx] / avg[f_idx])
                        total += weights[f_idx] * tf * (K1 + 1.0) / (tf + norm)
                scores[doc] += idf * total
                matched[doc].append(term)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.ids[item[0]]))[:k]
        return [
            {"id": self.ids[doc], "name": self._names[doc], "path": self._paths[doc],
             "score": score, "matched": matched[doc]}
            for doc, score in ranked
        ]


# ---------------------------------------------------------------- shipped file

def index_file_bytes(source: dict) -> bytes:
    """The shipped ``data/gate-index.json.gz`` for a source corpus: compact JSON, gzip with mtime 0, so the same
    source always gives the same bytes."""
    data = json.dumps(Index.build(source).to_dict(), separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return gzip.compress(data.encode("ascii"), compresslevel=9, mtime=0)


_LOADED: dict = {}
_LOCK = threading.Lock()


def load(index_path: Path | str) -> Index:
    """The shipped index at ``index_path``, parsed once per process (keyed by path and file sha256).

    Reads only that file: no corpus, no body, no cache written anywhere."""
    try:
        raw = Path(index_path).read_bytes()
    except OSError as exc:
        raise CorpusError(f"cannot read index file {index_path}: {exc}") from exc
    key = (str(index_path), hashlib.sha256(raw).hexdigest())
    with _LOCK:
        hit = _LOADED.get(key)
        if hit is None:
            try:
                data = json.loads(corpus_json_bytes(raw).decode("utf-8"))
            except ValueError as exc:
                raise CorpusError(f"cannot read index file {index_path}: {exc}") from exc
            hit = _LOADED[key] = Index.from_dict(data)
    return hit
