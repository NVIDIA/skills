# Skill ranking router

The relevance gate loads the bundled router when `v2.enabled` is true in [gate-config.json](../../../../data/gate-config.json).
The router uses `index.dat`, `weights/gd/weights.json` and the shared word table in [../embed/](../embed/).
The recommendation lists skills returned by this router.

## What goes here

- `router.py`, which defines `route(prompt: str) -> {"skills": [{"id": str, "score": float, "reason": str}], "abstain": bool}`.
- The artifacts `router.py` loads, at paths relative to its own file.

## Contract the hook enforces

- At most 3 skills, in descending score, each id present in `scripts/data/corpus.json.gz`.
- `abstain` is true exactly when `skills` is empty.
- Python standard library only, no network, and nothing written to stdout, because stdout carries the hook output.
- The import and the `route` call together finish within `budget_ms`.

A breach of any of these, a missing `router.py`, an import error or an exception costs the gate its v2 signal, recorded as `v2:<kind>` in the stage-log field `degraded_reasons`.
With no skills from this router there is no note, even when the lexicon or BM25 signal fires.
