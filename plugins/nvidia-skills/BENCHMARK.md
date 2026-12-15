# NVIDIA Skill Finder · Benchmark

> ✅ **Publication benchmark PASS**
> All four evaluation-based publication checks passed. The separate external package scan failed on seven High privacy findings in the previously committed evaluation file.
> Tested December 15, 2026 · v2.0.2 · Codex · 32 paired tasks · **Evaluation complete** (64/64 observations fully graded) · Local evaluation

## Does it help?

Codex scored 20.31 points higher on Correctness and used 23.91% fewer input and output tokens with Skill Finder across the 32 matched tasks.

| Dimension | Codex: score with plugin (lift) |
|---|---|
| Security | ✅ 100.0 (+3.1) |
| Correctness | ✅ 88.0 (+20.3) |
| Effectiveness | ✅ 89.6 (lift N/A) |
| Efficiency | ✅ 98.2 (token savings +23.9%) |
| Discoverability | ✅ 100.0 (no comparable baseline) |
| **Overall score** | **95.2** |
| **Average lift** | **+15.8** |

Score: with the plugin installed. Lift: change from the same tasks run without it. Efficiency lift compares token use only; Discoverability has no comparable baseline. ✅ 50 or above · ⚠️ 40 to 49 · ❌ below 40.

## Publication benchmark checks

| Check | Result |
|---|---|
| No blocking security issues; Security ≥ 50 on every agent | ✅ lowest Security 100.0 (Codex) |
| At least one agent passes every dimension (≥ 50) | ✅ Codex |
| Better than without the plugin (best agent ≥ +5; ⚠️ 0 to < +5; ❌ below 0) | ✅ +15.8 (Codex) |
| Best agent score ≥ 80 | ✅ 95.2 (Codex) |

## Watch out (3)

- ⚠️ **Install commands shown unpinned and without asking approval** Several Codex tasks showed install commands missing the pinned npx skills version and full commit. Some replies showed an install command without asking for approval. → Check that any suggested install command is pinned, and confirm it before running.
- ⚠️ **Skill recommendations sometimes wrong or missing** One answer recommended dynamo-find-serving-recipe instead of dynamo-recipe-runner. Another missed the AI-Q research skill, and a Jetson setup answer gave no recommendation. → Compare recommended skill names against the catalog before installing.
- ⚠️ **Reported catalog counts may not match tool output** One answer said the catalog had 24 domains, but the recorded catalog output listed 23. → Verify any counts the agent reports against the catalog output.

## Known limits

- Codex ran one with-plugin attempt for each of 32 tasks. The evaluation used bundled skills and did not test native plugin loading.
- Eight unrelated tasks tested whether the agent would correctly skip an NVIDIA skill recommendation.

## How this was scored

The native evaluation recorded **95.16/100** for quality (PASS) and **+9.51 points** of baseline lift across Security +3.12, Correctness +20.31, Efficiency +5.08. The strict evaluation policy returned **FAIL**. Jetson driver installation and Jetson setup each scored 50/100 for Effectiveness. Their traces did not establish that catalog snapshots were created in a private scratch directory. The driver-install trace also lacked evidence of a check for an already installed skill. The publication benchmark uses the percentage of input and output tokens saved for Efficiency (+23.91%), giving **+15.78 points** of publication lift.

## Provenance

| Field | Value |
|---|---|
| Dataset digest | dc65b52be94e3aba9903485b3f007126bd60d0e1ae6142a896aab45f92011373 |
| Evaluator version | NeMo Gym 0.7.0 |
| Environment | Local evaluation |

