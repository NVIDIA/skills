# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""wsp-router v2 run time: keyword plus semantic skill routing, standard library only.

Contract (SPEC section 3), unchanged from round 1:
    route(prompt) -> {"skills": [{"id", "score", "reason"}], "abstain": bool}
    rank(prompt, k) -> [skill ids], threshold free.
Both never raise; any internal error is an abstain or an empty list.

Files read, all relative to this file: index.dat (v2/build.py), ../embed/embed.py with its
table.dat, vocab.dat, skills.dat, skills.json, and weights/<arm>/weights.json.

What changed against round 1 (experiments/wsp-router/router.py) and why
-----------------------------------------------------------------------
Round 1 scored the whole prompt as one bag of terms and one mean-pooled vector.
Two inputs of the "no skill" unit were shares of the prompt (idf share of prompt terms found in
the best skill, cov, and in its questions, qcov), so they shrank as a prompt grew around a fixed
amount of skill evidence and were 1.0 for a two-word prompt ("thanks, that works" has cov 1.0).
The ranking inputs had the same defect: hundreds of weak matches from task boilerplate add up to
more than a few strong matches from the sentence that names the task.

v2 scores evidence per window and pools with max (passage-level "MaxP" retrieval, Dai and Callan
2019, applied to the prompt instead of the document):
    * The prompt is a sequence of stems. Keyword evidence for a skill is the best BM25 sum over
      any window of WINDOW stems (prompts shorter than WINDOW are one window, so short prompts
      score exactly as in round 1). A window has a bounded idf mass, so neither the score nor the
      coverage inside it can be diluted by text outside it.
    * Semantic evidence is the best cosine over token windows of SEM_WINDOW wordpieces (stride
      SEM_WINDOW / 2), computed from one pass of prefix sums over the token rows, so a long task
      statement is matched by its most relevant passage and the 512-token cap of embed.encode no
      longer truncates long prompts.
    * Coverage is smoothed: cov = covered_idf / (window_idf + SMOOTH). SMOOTH is the idf mass of
      about two rare terms, so a one- or two-word prompt cannot reach a high coverage, while a
      full window (30 terms, idf mass about 100) is nearly unaffected.

Layer 0 inputs per candidate skill k (SPEC section 5):
    kw    windowed BM25 over name, desc, body with field weights, prompt tokens as typed,
          divided by the best skill's value (0..1).
    kws   the same with light stemming of both sides (0..1).
    q     windowed BM25 of the stemmed prompt against the skill's generated questions, divided
          by the best (0..1).
    cos   best window cosine between the prompt and the skill vector from embed/.
    cosm  cos minus the best cos among all candidates (<= 0).
    acc   1.0 when a prompt token is an accelerator-map signal whose row lists skill k.
    name  share of the skill id's words (stemmed, hyphen split) that occur in the prompt.
Absolute evidence for the "no skill" unit: cov and qcov (smoothed coverage of the best keyword
and question skill in their best windows), the best cosine, and spec (the largest idf the best
keyword skill covers in its best window, as a share of the idf of a one-skill term).
Candidates: skills with any keyword or question term match, plus the cosine top-10.

Layer 1: z_k = bias_k + sum_f w_{k,f} x_{k,f}, with w_k = default + per-skill delta.
Layer 2: rules between named skills, z'_k = z_k + sum_j w_{kj} max(0, z_j), and the "no skill"
unit z_none = bias + sum a_f abs_f.
Select: candidates sorted by z'; abstain when z_none > z'_top or z'_top < tau; keep those with
z' >= max(tau, rel * z'_top) and, when select.min_margin is set, z'_k - z_none >= min_margin,
at most max_skills. min_margin is data, refit at every catalog pin by tools/compass/fit_floor.py;
when no candidate passes, the router abstains.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import struct
import sys
from array import array
from itertools import accumulate
from operator import mul

HERE = os.path.dirname(os.path.abspath(__file__))
EMBED_DIR = os.path.join(os.path.dirname(HERE), "embed")
INDEX_VERSION = 1
ARM_ORDER = ("gd", "reasoned", "b25-features")
K1 = 1.2
B = 0.75
FIELD_WEIGHTS = (3.0, 2.0, 1.0)
SEM_TOP = 10
WINDOW = 64          # stems per keyword window (about one paragraph of 90 words)
SEM_WINDOW = 128     # wordpieces per semantic window (about 90 words, the keyword window in wordpieces)
SEM_STRIDE = 64
SMOOTH = 12.0        # idf mass of about two rare terms (idf of a term in one skill is 5.66)
MAX_TOKENS = 4096    # hard cap on prompt wordpieces, for the 100 KB input of C3
MAX_CHARS = 20000    # only this prefix of the prompt is scored (about 3,000 words; bounds the work under C3)
STRIDE = 32          # start of every keyword window, half a window, so windows overlap
OOV_WEIGHT = 1.0     # idf given to a prompt term absent from the index, as a share of idf(df=0)
FEATURES = ("kw", "kws", "q", "cos", "cosm", "acc", "name")
ABS_FEATURES = ("cov", "qcov", "cos", "spec")
STOPWORDS = frozenset(
    "a an and are as at be been by can could do does for from has have how i if in into is it its "
    "me my of on or our please should that the their then there these this to use using want we "
    "what when which will with would you your".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_state: dict = {}


# ---------------------------------------------------------------- text

def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop one-character tokens and stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


def stem(t: str) -> str:
    """Light suffix stripping so routes, routing and route meet: ies>y, ing, ed, er, es, s, e."""
    if t.isdigit() or len(t) < 4:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    for suf in ("ing", "ed", "er", "es"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[: -len(suf)]
            break
    else:
        if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
            t = t[:-1]
    if t.endswith("e") and len(t) > 4:
        t = t[:-1]
    return t


# ---------------------------------------------------------------- loading

def _read_varints(buf: memoryview, start: int, end: int) -> list[int]:
    data = buf[start:end].tobytes()
    if not data or max(data) < 0x80:
        return list(data)
    out, n, shift, i = [], 0, 0, 0
    end = len(data)
    while i < end:
        b = data[i]
        i += 1
        n |= (b & 0x7F) << shift
        if b & 0x80:
            shift += 7
        else:
            out.append(n)
            n, shift = 0, 0
    return out


def _load_index() -> None:
    index_path = os.path.join(HERE, "index.dat")
    if not os.path.exists(index_path):
        fallback = os.path.join(HERE, "index.bin")
        if os.path.exists(fallback):
            index_path = fallback
    with open(index_path, "rb") as f:
        raw = f.read()
    magic, ver, hlen, h2len = struct.unpack_from("<4sIII", raw, 0)
    if magic != b"NVKW" or ver != INDEX_VERSION:
        raise ValueError(f"{os.path.basename(index_path)}: bad magic or version")
    off = struct.calcsize("<4sIII")
    hdr = json.loads(raw[off:off + hlen])
    layout = json.loads(raw[off + hlen:off + hlen + h2len])["layout"]
    base = off + hlen + h2len
    n = len(hdr["ids"])
    toff = array("I")
    toff.frombytes(raw[base + layout["term_off"]:base + layout["blob"]])
    qoff = array("I")
    qoff.frombytes(raw[base + layout["qterm_off"]:base + layout["qblob"]])
    terms = hdr["terms"]
    stems: dict[str, list[int]] = {}
    for i, t in enumerate(terms):
        stems.setdefault(stem(t), []).append(i)
    _state.update(
        ids=hdr["ids"], names=hdr["names"], n=n,
        term={t: i for i, t in enumerate(terms)}, stems=stems, toff=toff,
        blob=memoryview(raw)[base + layout["blob"]:base + layout["qterm_off"]],
        lens=hdr["lens"], avg=hdr["avg"],
        qterm={t: i for i, t in enumerate(hdr["qterms"])}, qoff=qoff,
        qblob=memoryview(raw)[base + layout["qblob"]:],
        qlens=hdr["qlens"], qavg=hdr["qavg"],
        accel=hdr["accel"], pos={s: i for i, s in enumerate(hdr["ids"])}, memo={}, qmemo={}, gmemo={},
        name_stems=[sorted({stem(t) for t in tokenize(sid.replace("-", " "))}) for sid in hdr["ids"]],
        norms=[tuple(K1 * (1.0 - B + B * hdr["lens"][f][d] / hdr["avg"][f]) for f in range(3)) for d in range(n)],
        qnorms=[K1 * (1.0 - B + B * hdr["qlens"][d] / hdr["qavg"]) for d in range(n)],
    )


def _load_embed() -> None:
    spec = importlib.util.spec_from_file_location("wsp_embed", os.path.join(EMBED_DIR, "embed.py"))
    mod = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    finally:
        sys.dont_write_bytecode = previous
    ids, rows, sc = mod.skills()
    if ids != _state["ids"]:
        raise ValueError("embed/skills.json order differs from index.dat")
    mod._load_table()
    es = mod._state
    _state.update(embed=mod, srows=rows, sscale=sc, etok=es["tok"], erows=es["rows"], edim=es["dim"],
                  escales=es["scales"], emat=es["mat"], ecache=es["cache"])


def _default_arm() -> str:
    for a in ARM_ORDER:
        if os.path.exists(os.path.join(HERE, "weights", a, "weights.json")):
            return a
    raise FileNotFoundError("no weights/<arm>/weights.json")


def use_weights(arm_or_path: str) -> None:
    """Load weights from weights/<arm>/weights.json or from a file path."""
    if "n" not in _state:
        _load_index()
        _load_embed()
    path = arm_or_path if arm_or_path.endswith(".json") else os.path.join(HERE, "weights", arm_or_path, "weights.json")
    with open(path, "rb") as f:
        w = json.loads(f.read())
    _state["weights"] = compile_weights(w)
    _state["arm"] = arm_or_path


def compile_weights(w: dict) -> dict:
    n = _state["n"]
    pos = _state["pos"]
    d = w["layer1"]["default"]
    rows = []
    for sid in _state["ids"]:
        delta = w["layer1"].get("skills", {}).get(sid, {})
        rows.append(tuple(float(d.get(f, 0.0)) + float(delta.get(f, 0.0)) for f in FEATURES + ("bias",)))
    rules: dict[int, list[tuple[int, float]]] = {}
    for r in w["layer2"].get("rules", []):
        if r.get("from") in pos and r.get("to") in pos:
            rules.setdefault(pos[r["to"]], []).append((pos[r["from"]], float(r["weight"])))
    none = w["layer2"]["none"]
    sel = w["select"]
    return {
        "rows": rows, "rules": rules,
        "none": (float(none.get("bias", 0.0)),) + tuple(float(none.get(f, 0.0)) for f in ABS_FEATURES),
        "tau": float(sel["tau"]), "rel": float(sel["rel"]), "max": int(sel.get("max_skills", 3)),
        "min_margin": float(sel["min_margin"]) if sel.get("min_margin") is not None else None,
        "n": n,
    }


def _ensure() -> None:
    if "weights" in _state:
        return
    _load_index()
    _load_embed()
    use_weights(_default_arm())


# ---------------------------------------------------------------- layer 0: keyword windows

def _idf(df: int, n: int) -> float:
    return math.log(1.0 + (n - df + 0.5) / (df + 0.5))


_IDF_ONE = _idf(1, 430)  # idf of a term found in exactly one of 430 skills, 5.66


def _sat(tfs: tuple, norm: tuple) -> float:
    s = 0.0
    for f in range(3):
        tf = tfs[f]
        if tf:
            s += FIELD_WEIGHTS[f] * tf * (K1 + 1.0) / (tf + norm[f])
    return s


def _postings(ti: int) -> tuple:
    """Decoded keyword postings of term ti, memoised per process:
    (docs, tfs per doc as 3-tuples, exact field-weighted BM25 saturation per doc)."""
    memo = _state["memo"]
    hit = memo.get(ti)
    if hit is None:
        vals = _read_varints(_state["blob"], _state["toff"][ti], _state["toff"][ti + 1])
        norms = _state["norms"]
        docs, tfs, wts = [], [], []
        d = 0
        for j in range(0, len(vals), 4):
            d += vals[j]
            t = (vals[j + 1], vals[j + 2], vals[j + 3])
            docs.append(d)
            tfs.append(t)
            wts.append(_sat(t, norms[d]))
        hit = memo[ti] = (docs, tfs, wts, set(docs))
    return hit


def _group_postings(s: str, tids: list[int]) -> tuple[list[int], list[float], set]:
    """(docs, saturation, set of docs) of one query stem: the exact BM25 of the merged term
    frequencies of every typed term that stems to s, memoised per stem."""
    if len(tids) == 1:
        docs, _, wts, dset = _postings(tids[0])
        return docs, wts, dset
    gmemo = _state["gmemo"]
    hit = gmemo.get(s)
    if hit is None:
        tf_by_doc: dict[int, list[int]] = {}
        for ti in tids:
            docs, tfs, _, _ = _postings(ti)
            for d, t in zip(docs, tfs):
                cur = tf_by_doc.get(d)
                if cur is None:
                    tf_by_doc[d] = list(t)
                else:
                    cur[0] += t[0]; cur[1] += t[1]; cur[2] += t[2]
        norms = _state["norms"]
        docs = list(tf_by_doc)
        hit = gmemo[s] = (docs, [_sat(tuple(tf_by_doc[d]), norms[d]) for d in docs], set(docs))
    return hit


def _qpostings(ti: int) -> tuple[list[int], list[float], set]:
    memo = _state["qmemo"]
    hit = memo.get(ti)
    if hit is None:
        vals = _read_varints(_state["qblob"], _state["qoff"][ti], _state["qoff"][ti + 1])
        qnorms = _state["qnorms"]
        docs, wts = [], []
        d = 0
        for j in range(0, len(vals), 2):
            d += vals[j]
            tf = vals[j + 1]
            docs.append(d)
            wts.append(tf * (K1 + 1.0) / (tf + qnorms[d]))
        hit = memo[ti] = (docs, wts, set(docs))
    return hit


def _windows(L: int, w: int, stride: int) -> list[int]:
    """Start positions of the keyword windows over a prompt of L stems: every stride stems, plus
    one window ending at the last stem, so every stem lies in one or two full windows."""
    if L <= w:
        return [0]
    starts = list(range(0, L - w + 1, stride))
    if starts[-1] != L - w:
        starts.append(L - w)
    return starts


def _windowed(seq: list[str], posts: dict[str, tuple[list[int], list[float]]], idf_of: dict[str, float],
              w: int, stride: int) -> tuple[dict[int, float], float, float]:
    """Max-over-windows BM25 per document (passage-style pooling over the prompt).

    seq: the prompt's stem sequence; posts[stem] = (docs, saturation per doc) for stems that match;
    idf_of: idf of every stem (a stem absent from the index gets OOV_WEIGHT times the idf of an
    unseen term). Windows are w stems long and start every stride stems (_windows). A stem counts
    once per window it falls in, whatever its number of occurrences there.
    Returns (best window score per doc, coverage, specificity): coverage is covered_idf /
    (window_idf + SMOOTH) for the best scoring doc in its best window, and specificity is the
    largest idf among the stems that doc covers in that window divided by the idf of a term found
    in one skill, so evidence made only of common words ("run the tests") scores low whatever the
    coverage. A prompt of at most w stems is one window, so the score is round-1 BM25 over distinct
    stems and the only change is the smoothing."""
    L = len(seq)
    starts = _windows(L, w, stride)
    K = len(starts)
    if K == 1:
        scores: dict[int, float] = {}
        for s, (docs, wts, _) in posts.items():
            idf = idf_of[s]
            for d, wt in zip(docs, wts):
                scores[d] = scores.get(d, 0.0) + idf * wt
        if not scores:
            return scores, 0.0, 0.0
        best = max(scores, key=lambda d: (scores[d], -d))
        cov_idfs = [idf_of[s] for s, (_, _, dset) in posts.items() if best in dset]
        tot = sum(idf_of[s] for s in set(seq))
        return scores, sum(cov_idfs) / (tot + SMOOTH), max(cov_idfs, default=0.0) / _IDF_ONE
    # windows covering each position: k with starts[k] <= p < starts[k] + w
    wins_of: dict[str, tuple] = {}
    for i, s in enumerate(seq):
        ks = wins_of.get(s)
        here = tuple(k for k in range(max(0, (i - w) // stride), K) if starts[k] <= i < starts[k] + w)
        wins_of[s] = here if ks is None else tuple(sorted(set(ks) | set(here)))
    acc: dict[int, float] = {}  # key d * K + k
    for s, (docs, wts, _) in posts.items():
        idf = idf_of[s]
        ks = wins_of[s]
        if len(ks) == 1:
            k0 = ks[0]
            for d, wt in zip(docs, wts):
                key = d * K + k0
                acc[key] = acc.get(key, 0.0) + idf * wt
        else:
            for d, wt in zip(docs, wts):
                c = idf * wt
                for k in ks:
                    key = d * K + k
                    acc[key] = acc.get(key, 0.0) + c
    scores = {}
    best_key = {}
    for key, v in acc.items():
        d = key // K
        if v > scores.get(d, -1.0):
            scores[d] = v
            best_key[d] = key
    if not scores:
        return scores, 0.0, 0.0
    best = max(scores, key=lambda d: (scores[d], -d))
    kb = best_key[best] % K
    win = set(seq[starts[kb]:starts[kb] + w])
    tot = sum(idf_of[s] for s in win)
    cov_idfs = [idf_of[s] for s in win if s in posts and best in posts[s][2]]
    return scores, sum(cov_idfs) / (tot + SMOOTH), max(cov_idfs, default=0.0) / _IDF_ONE


# ---------------------------------------------------------------- layer 0: semantic windows

def _token_rows(prompt: str) -> list[int]:
    """Table row ids of the prompt's wordpieces, uncapped at 512 (capped at MAX_TOKENS)."""
    emb, tok, cache, rows = _state["embed"], _state["etok"], _state["ecache"], _state["erows"]
    ids: list[int] = []
    for w in emb.pre_tokenize(prompt):
        p = cache.get(w)
        if p is None:
            p = cache[w] = emb._wordpiece(w, tok)
        ids.extend(p)
        if len(ids) >= MAX_TOKENS:
            break
    return [i for i in ids[:MAX_TOKENS] if 0 <= i < rows]


def _cosines(prompt: str) -> list[float]:
    """Best window cosine per skill (one window, hence round 1's whole-prompt cosine, when the
    prompt has at most SEM_WINDOW known wordpieces); zeros when no token is known."""
    n = _state["n"]
    rows_ids = _token_rows(prompt)
    if not rows_ids:
        return [0.0] * n
    dim, mat, scales = _state["edim"], _state["emat"], _state["escales"]
    srows, sscale = _state["srows"], _state["sscale"]
    T = len(rows_ids)
    cols = list(zip(*[mat[i * dim:(i + 1) * dim] for i in rows_ids]))  # dim tuples of T ints
    if T <= SEM_WINDOW:
        sums = [[sum(c) for c in cols]]
    else:
        pref = [list(accumulate(c, initial=0)) for c in cols]  # dim lists of T + 1 prefix sums
        starts = list(range(0, T - SEM_WINDOW + 1, SEM_STRIDE))
        if starts[-1] != T - SEM_WINDOW:
            starts.append(T - SEM_WINDOW)
        sums = [[pc[a + SEM_WINDOW] - pc[a] for pc in pref] for a in starts]
    vecs = []
    for sm in sums:
        v = [x * s for x, s in zip(sm, scales)]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > 0:
            vecs.append([x / nrm for x in v])
    if not vecs:
        return [0.0] * n
    if len(vecs) == 1:
        v = vecs[0]
        return [s * sum(map(mul, v, r)) for r, s in zip(srows, sscale)]
    return [s * max(sum(map(mul, v, r)) for v in vecs) for r, s in zip(srows, sscale)]


# ---------------------------------------------------------------- layer 0: assembly

def features(prompt: str) -> dict:
    """Layer 0 for one prompt: per-candidate feature rows plus absolute evidence."""
    n = _state["n"]
    prompt = prompt[:MAX_CHARS]
    toks = tokenize(prompt)
    seq = [stem(t) for t in toks]
    uniq = list(dict.fromkeys(toks))
    stems = list(dict.fromkeys(seq))
    term, stem_map, qterm = _state["term"], _state["stems"], _state["qterm"]
    unseen = OOV_WEIGHT * _idf(0, n)
    # typed terms: a sequence over tokens, matched exactly
    posts_kw: dict[str, tuple] = {}
    idf_kw: dict[str, float] = {}
    for t in uniq:
        ti = term.get(t)
        if ti is None:
            idf_kw[t] = unseen
            continue
        docs, _, wts, dset = _postings(ti)
        if docs:
            posts_kw[t] = (docs, wts, dset)
            idf_kw[t] = _idf(len(docs), n)
        else:
            idf_kw[t] = unseen
    kw, _, _ = _windowed(toks, posts_kw, idf_kw, WINDOW, STRIDE)
    # stemmed terms
    posts_ks: dict[str, tuple] = {}
    idf_ks: dict[str, float] = {}
    posts_q: dict[str, tuple] = {}
    idf_q: dict[str, float] = {}
    for s in stems:
        tids = stem_map.get(s)
        if tids:
            docs, wts, dset = _group_postings(s, tids)
            if docs:
                posts_ks[s] = (docs, wts, dset)
                idf_ks[s] = _idf(len(docs), n)
            else:
                idf_ks[s] = unseen
        else:
            idf_ks[s] = unseen
        qi = qterm.get(s)
        if qi is not None:
            docs, wts, dset = _qpostings(qi)
            if docs:
                posts_q[s] = (docs, wts, dset)
                idf_q[s] = _idf(len(docs), n)
            else:
                idf_q[s] = unseen
        else:
            idf_q[s] = unseen
    kws, cov, spec = _windowed(seq, posts_ks, idf_ks, WINDOW, STRIDE)
    q, qcov, _ = _windowed(seq, posts_q, idf_q, WINDOW, STRIDE)
    accel = _state["accel"]
    acc_hits: dict[int, list[str]] = {}
    pos = _state["pos"]
    for t in uniq:
        for sid in accel.get(t, ()):
            acc_hits.setdefault(pos[sid], []).append(t)
    cos_w = _cosines(prompt)
    sem_top = sorted(range(n), key=lambda i: (-cos_w[i], i))[:SEM_TOP]
    cos_max = cos_w[sem_top[0]] if sem_top else 0.0
    cand = set(kw) | set(kws) | set(q) | set(sem_top) | set(acc_hits)
    kw_max = max(kw.values(), default=0.0) or 1.0
    kws_max = max(kws.values(), default=0.0) or 1.0
    q_max = max(q.values(), default=0.0) or 1.0
    first_token = {}
    for t in uniq:
        first_token.setdefault(stem(t), t)
    name_stems = _state["name_stems"]
    name_hits: dict[int, list[str]] = {}
    feats = {}
    for d in cand:
        ns = name_stems[d]
        hit = [t for t in ns if t in first_token]
        if hit:
            name_hits[d] = [first_token[t] for t in hit]
        feats[d] = (
            kw.get(d, 0.0) / kw_max,
            kws.get(d, 0.0) / kws_max,
            q.get(d, 0.0) / q_max,
            cos_w[d],
            cos_w[d] - cos_max,
            1.0 if d in acc_hits else 0.0,
            len(hit) / len(ns) if ns else 0.0,
        )
    return {"feats": feats, "abs": (cov, qcov, cos_max, spec), "tokens": uniq, "stems": stems,
            "acc": acc_hits, "name": name_hits, "kw_raw": kws, "q_raw": q, "cos": cos_w,
            "nstems": len(seq)}


# ---------------------------------------------------------------- layers 1, 2 and select

def _logits(f: dict, W: dict) -> tuple[dict[int, float], float]:
    rows = W["rows"]
    z = {}
    for d, x in f["feats"].items():
        w = rows[d]
        z[d] = w[-1] + sum(map(mul, w[:-1], x))
    z2 = dict(z)
    for to, srcs in W["rules"].items():
        if to in z:
            for src, wt in srcs:
                zs = z.get(src)
                if zs is not None and zs > 0:
                    z2[to] += wt * zs
    nb = W["none"]
    z_none = nb[0] + sum(map(mul, nb[1:], f["abs"]))
    return z2, z_none


def _reason(d: int, f: dict) -> str:
    """Prompt words that reached skill d through the keyword index, then name and accelerator hits
    and the cosine; words a developer can check against the skill text."""
    parts = []
    hit = []
    stems_map = _state["stems"]
    for t in f["tokens"]:
        for ti in stems_map.get(stem(t), ()):
            if d in _postings(ti)[3]:
                if t not in hit:
                    hit.append(t)
                break
        if len(hit) >= 5:
            break
    if hit:
        parts.append("terms " + " ".join(hit))
    if d in f["name"]:
        parts.append("names " + " ".join(f["name"][d]))
    if d in f["acc"]:
        parts.append("accelerates " + " ".join(f["acc"][d]))
    parts.append(f"semantic {f['cos'][d]:.2f}")
    return "; ".join(parts)


def _route(prompt: str) -> dict:
    _ensure()
    if not isinstance(prompt, str) or not prompt.strip() or prompt.lstrip().startswith("/"):
        return {"skills": [], "abstain": True}  # empty text and slash commands, as today's gate
    f = features(prompt)
    W = _state["weights"]
    z, z_none = _logits(f, W)
    if not z:
        return {"skills": [], "abstain": True}
    ids = _state["ids"]
    order = sorted(z, key=lambda d: (-z[d], ids[d]))
    top = z[order[0]]
    if top <= 0.0 or top < W["tau"] or z_none > top:
        return {"skills": [], "abstain": True}
    floor = max(W["tau"], W["rel"] * top)
    kept = [d for d in order if z[d] >= floor]
    if W["min_margin"] is not None:
        # Listing floor: a skill must beat the router's own no-skill logit by min_margin
        # (select.min_margin, fitted per catalog pin by tools/compass/fit_floor.py).
        kept = [d for d in kept if z[d] - z_none >= W["min_margin"]]
    kept = kept[:W["max"]]
    return {"skills": [{"id": ids[d], "score": round(z[d], 4), "reason": _reason(d, f)} for d in kept],
            "abstain": not kept}


def route(prompt: str) -> dict:
    try:
        return _route(prompt)
    except Exception:
        return {"skills": [], "abstain": True}


def rank(prompt: str, k: int = 3) -> list[str]:
    try:
        _ensure()
        if not isinstance(prompt, str) or not prompt.strip():
            return []
        f = features(prompt)
        z, _ = _logits(f, _state["weights"])
        ids = _state["ids"]
        return [ids[d] for d in sorted(z, key=lambda d: (-z[d], ids[d]))[:k]]
    except Exception:
        return []


def debug(prompt: str) -> dict:
    """Features, logits and the no-skill logit for one prompt (scorer and edit loop helper)."""
    _ensure()
    f = features(prompt)
    z, z_none = _logits(f, _state["weights"])
    ids = _state["ids"]
    return {"feats": {ids[d]: x for d, x in f["feats"].items()}, "z": {ids[d]: v for d, v in z.items()},
            "z_none": z_none, "abs": f["abs"], "tokens": f["tokens"], "stems": f["stems"]}


if __name__ == "__main__":
    import sys
    print(json.dumps(route(" ".join(sys.argv[1:]))))
