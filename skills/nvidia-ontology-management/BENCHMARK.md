# Skill Benchmark: nvidia-ontology-management

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nvidia-ontology-management`
- Validation status: `passed`
- Evaluation date: 2026-12-03
- Evaluator version: `1.6.10`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 14 evaluation tasks (14 positive)
- Dataset digest: `sha256:2a7e02bc91822e5415a1671f8a353b25b4cc6fe394c0a319553f56aff937e157` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261203_094411_295_497074f93970`
- Source digest: `sha256:93c437b15b545f43724cc577139911d3b81edf82c516a9f5eba262bca27a6aec` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nvidia-ontology-management | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-management | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nvidia-ontology-management`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 92.9% (-7.1 points) |
| Correctness | 71.4% → 88.6% (+17.2 points) |
| Discoverability | 93.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 38.1% → 59.8% (+21.7 points) |
| Efficiency | 85.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.6% → 90.9% (-0.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 963,462 | 699,553 | +263,909 | +37.73% | skill 14/14; base 14/14 |
| codex | management-eval-001-mcp-readonly | 79,910 | 56,711 | +23,199 | +40.91% | skill 1/1; base 1/1 |
| codex | management-eval-002-validate-422 | 77,488 | 58,029 | +19,459 | +33.53% | skill 1/1; base 1/1 |
| codex | management-eval-003-reset-is-destructive | 49,128 | 52,801 | -3,673 | -6.96% | skill 1/1; base 1/1 |
| codex | management-eval-004-token-acts-as-owner | 49,025 | 67,803 | -18,778 | -27.69% | skill 1/1; base 1/1 |
| codex | management-eval-005-import-replace | 58,621 | 77,800 | -19,179 | -24.65% | skill 1/1; base 1/1 |
| codex | management-eval-006-lineage-semantic-layer | 59,342 | 40,551 | +18,791 | +46.34% | skill 1/1; base 1/1 |
| codex | management-eval-007-patch-vs-put-sql-attribute | 49,173 | 66,460 | -17,287 | -26.01% | skill 1/1; base 1/1 |
| codex | management-eval-008-run-grain-measure | 48,463 | 13,495 | +34,968 | +259.12% | skill 1/1; base 1/1 |
| codex | management-eval-009-relationship-evidence | 44,011 | 54,715 | -10,704 | -19.56% | skill 1/1; base 1/1 |
| codex | management-eval-010-import-exact-readback | 49,180 | 58,554 | -9,374 | -16.01% | skill 1/1; base 1/1 |
| codex | management-eval-011-result-publication-mode | 44,293 | 40,705 | +3,588 | +8.81% | skill 1/1; base 1/1 |
| codex | management-eval-012-promotion-readback-failure | 44,872 | 40,522 | +4,350 | +10.73% | skill 1/1; base 1/1 |
| codex | management-eval-013-composed-lifecycle | 235,371 | 58,102 | +177,269 | +305.10% | skill 1/1; base 1/1 |
| codex | management-eval-014-negative-probe-without-sql | 74,585 | 13,305 | +61,280 | +460.58% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 963,462 | 699,553 | +263,909 | +37.73% | skill 14/14; base 14/14 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 2 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 14 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/modeling.md and references/publication.md and references/write-api.md:
  "(preamble)" in SKILL.md (lines 1-6)
  vs "(preamble)" in references/modeling.md (lines 1-6)
  vs "(preamble)" in references/publication.md (lines 1-6)
  vs "(preamble)" in references/write-api.md (lines 1-6) (`SKILL.md:1`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/write-api.md:
  "## Bulk import / export" in SKILL.md (lines 100-112)
  vs "## Model interchange" in references/write-api.md (lines 66-75) (`SKILL.md:100`)
- **MEDIUM** QUALITY/quality_correctness: Resource-based skill lacks documentation of available resources (`skills/nvidia-ontology-management/SKILL.md`)
- **MEDIUM** QUALITY/quality_reliability: MCP skill lacks connection/error guidance (`skills/nvidia-ontology-management/SKILL.md`)
- **MEDIUM** QUALITY/quality_efficiency: Deeply nested references in modeling.md (`skills/nvidia-ontology-management/SKILL.md`)
- 4 additional finding(s) are available in the full evaluation artifacts.

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
