# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only sentence encoder over the distilled NVIDIA word table.

Files (written by build_table.py, next to this module):
    table.dat   header b"NVWT" + <IIII version, rows R, dims D, median_token_length>,
                D float32 per-dimension scales, then R*D int8 (row-major).
    vocab.dat   header b"NVF1" + zlib-compressed JSON {"tokens": [...]} for every WordPiece
                string of potion-base-8M; the first R have a table row (row i = tokens[i]),
                the rest are kept only so that tokenization splits words exactly like potion's
                tokenizer.
    skills.dat  header b"NVSK" + <III version, N, D>, N float32 per-row scales, then N*D int8.
    skills.json {"ids": [...]} skill id for each skills.dat row.

Tokenizer. Mirrors the HF tokenizer potion-base-8M ships (bge-base-en-v1.5 WordPiece):
BertNormalizer (drop control chars, whitespace to space, spaces around CJK, NFD accent
strip, lowercase), BertPreTokenizer (split on whitespace, every punctuation character is
its own word), greedy longest-match WordPiece with "##" continuations, a word over 100
characters or with an unmatched remainder becomes [UNK]. Like model2vec, text is first cut
to 512 * median_token_length characters, tokens are cut to 512, and [UNK] is dropped.
A token that potion knows but the table does not hold (not needed by our vocabulary) is
dropped too and counted in encode_tokens()'s "missing".

Encoding: sum the int8 rows of the kept tokens, multiply by the per-dimension scales
(that equals the mean up to a constant), L2-normalize. Empty text gives a zero vector.

Public API: encode(text) -> list[float]; encode_tokens(text) -> dict;
skills() -> (ids, rows, scales); score_all(qvec) -> list[(score, id)]; DIM.
"""
from __future__ import annotations

import json
import os
import re
import struct
import unicodedata
import zlib
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_TOKENS = 512
MAX_WORD_CHARS = 100
VOCAB_MAGIC = b"NVF1"

_state: dict = {}


def _resolve_file(directory: str, primary: str, fallback: str) -> str:
    p = os.path.join(directory, primary)
    if os.path.exists(p):
        return p
    fb = os.path.join(directory, fallback)
    if os.path.exists(fb):
        return fb
    return p


def _load_vocab(vocab_path: str) -> list[str]:
    with open(vocab_path, "rb") as f:
        data = f.read()
    if data[:4] == VOCAB_MAGIC:
        data = zlib.decompress(data[4:])
    elif vocab_path.endswith(".dat"):
        raise ValueError(f"{os.path.basename(vocab_path)}: bad magic")
    return json.loads(data)["tokens"]


def _load_table(path: str | None = None) -> None:
    if "tok" in _state:
        return
    table_path = path or _resolve_file(HERE, "table.dat", "table.bin")
    with open(table_path, "rb") as f:
        raw = f.read()
    magic, _ver, rows, dims, mtl = struct.unpack_from("<4sIIII", raw, 0)
    if magic != b"NVWT":
        raise ValueError(f"{os.path.basename(table_path)}: bad magic")
    off = struct.calcsize("<4sIIII")
    scales = array("f")
    scales.frombytes(raw[off:off + 4 * dims])
    off += 4 * dims
    mat = array("b")
    mat.frombytes(raw[off:off + rows * dims])
    vocab_dir = os.path.dirname(os.path.abspath(path)) if path else HERE
    vocab_path = _resolve_file(vocab_dir, "vocab.dat", "vocab.json")
    if path and not os.path.exists(vocab_path):
        vocab_path = _resolve_file(HERE, "vocab.dat", "vocab.json")
    tokens = _load_vocab(vocab_path)
    _state.update(
        tok={t: i for i, t in enumerate(tokens)},
        rows=rows,
        dim=dims,
        scales=list(scales),
        mat=memoryview(mat),
        max_chars=MAX_TOKENS * mtl,
        cache={},
    )


# ---------------------------------------------------------------- tokenizer

_ASCII_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ASCII_SPLIT = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_ws(ch: str) -> bool:
    # HF tokenizers (Rust) uses char::is_whitespace; str.isspace matches it once controls are gone.
    return ch.isspace()


def _is_ctrl(ch: str) -> bool:
    if ch in "\t\n\r":
        return False
    return unicodedata.category(ch) in ("Cc", "Cf", "Cn", "Co")


def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF
            or 0x2A700 <= cp <= 0x2B73F or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF
            or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


def pre_tokenize(text: str) -> list[str]:
    """BertNormalizer + BertPreTokenizer: the list of words WordPiece sees."""
    if text.isascii():
        return _ASCII_SPLIT.findall(_ASCII_CTRL.sub("", text).lower())
    buf = []
    for ch in text:
        cp = ord(ch)
        if cp == 0 or cp == 0xFFFD or _is_ctrl(ch):
            continue
        if _is_ws(ch):
            buf.append(" ")
        elif _is_cjk(cp):
            buf.append(" " + ch + " ")
        else:
            buf.append(ch)
    text = unicodedata.normalize("NFD", "".join(buf))
    text = "".join(c for c in text if unicodedata.category(c) != "Mn").lower()
    words, cur = [], []
    for ch in text:
        if _is_ws(ch):
            if cur:
                words.append("".join(cur)); cur = []
        elif _is_punct(ch):
            if cur:
                words.append("".join(cur)); cur = []
            words.append(ch)
        else:
            cur.append(ch)
    if cur:
        words.append("".join(cur))
    return words


def _wordpiece(word: str, tok: dict) -> tuple:
    """Token ids of one word, or (-1,) for [UNK]."""
    if len(word) > MAX_WORD_CHARS:
        return (-1,)
    out, start, n = [], 0, len(word)
    while start < n:
        end, hit = n, -1
        while start < end:
            sub = word[start:end] if start == 0 else "##" + word[start:end]
            hit = tok.get(sub, -1)
            if hit >= 0:
                break
            end -= 1
        if hit < 0:
            return (-1,)
        out.append(hit)
        start = end
    return tuple(out)


def token_ids(text: str) -> list[int]:
    """potion token ids for text, after truncation, with [UNK] removed."""
    _load_table()
    tok, cache = _state["tok"], _state["cache"]
    ids: list[int] = []
    for w in pre_tokenize(text[: _state["max_chars"]]):
        p = cache.get(w)
        if p is None:
            p = cache[w] = _wordpiece(w, tok)
        ids.extend(p)
        if len(ids) >= MAX_TOKENS:
            break
    return [i for i in ids[:MAX_TOKENS] if i >= 0]


# ---------------------------------------------------------------- encoder

def encode_tokens(text: str) -> dict:
    """{"vec", "rows": table rows used, "kept": len(rows), "missing": potion tokens not in the table}."""
    ids = token_ids(text)
    rows, dim, mat = _state["rows"], _state["dim"], _state["mat"]
    kept = [i for i in ids if i < rows]
    if not kept:
        return {"vec": [0.0] * dim, "kept": 0, "missing": len(ids), "rows": kept}
    if len(kept) == 1:
        sums = mat[kept[0] * dim:(kept[0] + 1) * dim].tolist()
    else:
        sums = [sum(c) for c in zip(*[mat[i * dim:(i + 1) * dim] for i in kept])]
    v = [s * c for s, c in zip(sums, _state["scales"])]
    norm = sum(x * x for x in v) ** 0.5
    if norm == 0.0:
        return {"vec": [0.0] * dim, "kept": len(kept), "missing": len(ids) - len(kept), "rows": kept}
    return {"vec": [x / norm for x in v], "kept": len(kept), "missing": len(ids) - len(kept), "rows": kept}


def encode(text: str) -> list[float]:
    """Unit-length DIM-dimensional vector for text (zeros if no token is in the table)."""
    return encode_tokens(text)["vec"]


def dim() -> int:
    _load_table()
    return _state["dim"]


# ---------------------------------------------------------------- skills

def load_skills(bin_path: str | None = None, ids_path: str | None = None):
    """(ids, rows, scales): rows[i] is a memoryview of D int8 values, true vector = scales[i] * rows[i]."""
    bin_path = bin_path or _resolve_file(HERE, "skills.dat", "skills.bin")
    ids_path = ids_path or os.path.join(HERE, "skills.json")
    with open(bin_path, "rb") as f:
        raw = f.read()
    magic, _ver, n, d = struct.unpack_from("<4sIII", raw, 0)
    if magic != b"NVSK":
        raise ValueError(f"{os.path.basename(bin_path)}: bad magic")
    off = struct.calcsize("<4sIII")
    sc = array("f")
    sc.frombytes(raw[off:off + 4 * n])
    off += 4 * n
    m = array("b")
    m.frombytes(raw[off:off + n * d])
    mv = memoryview(m)
    rows = [mv[i * d:(i + 1) * d] for i in range(n)]
    with open(ids_path, "rb") as f:
        ids = json.loads(f.read())["ids"]
    return ids, rows, list(sc)


def skills():
    if "skills" not in _state:
        _state["skills"] = load_skills()
    return _state["skills"]


def score_all(qvec: list[float]) -> list[tuple[float, str]]:
    """Exact cosine of qvec against every shipped skill, best first (ties by id)."""
    from operator import mul
    ids, rows, sc = skills()
    out = [(s * sum(map(mul, qvec, r)), i) for i, r, s in zip(ids, rows, sc)]
    out.sort(key=lambda t: (-t[0], t[1]))
    return out
# The offline index writer (write_skills) lives only in experiments/wsp-router/embed/embed.py: the shipped plugin
# reads skills.dat and never writes its own files at runtime.
