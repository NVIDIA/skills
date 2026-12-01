# Router module slot: wsp

This folder is the `router_module_dir` that `scripts/data/gate-config.json` names under `v2_module`.
It holds the round 2 wsp-router (`experiments/wsp-router/v2/`, weights `gd`), copied with `index.dat` and `weights/gd/`; its shared word table lives in the sibling folder `../embed/` (`embed.py`, `table.dat`, `vocab.dat`, `skills.dat`, `skills.json`).
Since 0.3.7 the relevance gate (`scripts/lib/compass/gate.py`, `_v2_signal`) runs this router on every prompt it scores while `v2.enabled` is true in `scripts/data/gate-config.json`, and the note lists only the skills it keeps.
The `"router"` and `router_module_dir` keys in `scripts/data/router-config.json` do not change that; only the legacy BM25 pick in `tools/compass/compass_legacy/` reads them.
To update it, rebuild in `experiments/wsp-router/` and copy the same files again, keeping the corpus pin equal to `scripts/data/corpus.json.gz`.

## What goes here

- `router.py`, which defines `route(prompt: str) -> {"skills": [{"id": str, "score": float, "reason": str}], "abstain": bool}` as specified in `experiments/wsp-router/SPEC.md` section 3.
- The artifacts `router.py` loads, at paths relative to its own file.

## Contract the hook enforces

- At most 3 skills, in descending score, each id present in `scripts/data/corpus.json.gz`.
- `abstain` is true exactly when `skills` is empty.
- Python standard library only, no network, and nothing written to stdout, because stdout carries the hook output.
- The import and the `route` call together finish within `budget_ms`.

A breach of any of these, a missing `router.py`, an import error or an exception costs the gate its v2 signal, recorded as `v2:<kind>` in the stage-log field `degraded_reasons`.
With no skills from this router there is no note, even when the lexicon or BM25 signal fires.
