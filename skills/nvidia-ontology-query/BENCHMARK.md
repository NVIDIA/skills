# Skill Benchmark: nvidia-ontology-query

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nvidia-ontology-query`
- Validation status: `passed`
- Evaluation date: 2026-12-21
- Evaluator version: `1.6.18`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 15 evaluation tasks (15 positive)
- Dataset digest: `sha256:2fc13d03d161d75232cd22863d99bf440a6ea51472dc0271d0a4df8717034a69` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261221_172408_783_2669e8fbe170`
- Source digest: `sha256:a62e7962201373bea5bca483a41f6e322b20d18d4a163200a2b401bd825d0bd7` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nvidia-ontology-query | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nvidia-ontology-query | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nvidia-ontology-query`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 81.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 93.3% → 93.3% (±0.0 points) |
| Correctness | 68.0% → 89.3% (+21.3 points) |
| Discoverability | 84.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 43.3% → 52.8% (+9.5 points) |
| Efficiency | 88.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.8% → 90.0% (-0.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 2,062,963 | 1,654,078 | +408,885 | +24.72% | skill 15/15; base 15/15 |
| codex | query-eval-001-mcp-first | 49,422 | 47,480 | +1,942 | +4.09% | skill 1/1; base 1/1 |
| codex | query-eval-002-no-fastapi-public | 13,451 | 13,344 | +107 | +0.80% | skill 1/1; base 1/1 |
| codex | query-eval-003-conversation-409 | 57,281 | 55,444 | +1,837 | +3.31% | skill 1/1; base 1/1 |
| codex | query-eval-005-no-raw-schema-tools | 28,887 | 13,384 | +15,503 | +115.83% | skill 1/1; base 1/1 |
| codex | query-eval-006-cuopt-not-in-repo | 1,501,666 | 1,327,611 | +174,055 | +13.11% | skill 1/1; base 1/1 |
| codex | query-eval-007-readiness-before-retry | 28,855 | 13,276 | +15,579 | +117.35% | skill 1/1; base 1/1 |
| codex | query-eval-008-quantity-not-ratio | 45,239 | 13,343 | +31,896 | +239.05% | skill 1/1; base 1/1 |
| codex | query-eval-009-run-metric-fanout | 45,405 | 13,546 | +31,859 | +235.19% | skill 1/1; base 1/1 |
| codex | query-eval-010-scenario-lineage | 45,227 | 27,107 | +18,120 | +66.85% | skill 1/1; base 1/1 |
| codex | query-eval-011-prose-versus-rows | 45,169 | 13,266 | +31,903 | +240.49% | skill 1/1; base 1/1 |
| codex | query-eval-012-source-role | 45,287 | 13,444 | +31,843 | +236.86% | skill 1/1; base 1/1 |
| codex | query-eval-013-truncated-result | 45,160 | 13,321 | +31,839 | +239.01% | skill 1/1; base 1/1 |
| codex | query-eval-014-information-answer | 33,309 | 62,607 | -29,298 | -46.80% | skill 1/1; base 1/1 |
| codex | query-eval-015-unanswered-message | 33,225 | 13,457 | +19,768 | +146.90% | skill 1/1; base 1/1 |
| codex | query-eval-016-rest-order-count | 45,380 | 13,448 | +31,932 | +237.45% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,062,963 | 1,654,078 | +408,885 | +24.72% | skill 15/15; base 15/15 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 5 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 15 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/Skill instructs use of REST API with authentication headers/tokens but lacks an explicit user warning about sending user queries/data to a remote service and handling secrets. (SQP-2): Output Handling: Skill instructs use of REST API with authentication headers/tokens but lacks an explicit user warning about sending user queries/data to a remote service and handling secrets. (`SKILL.md:48`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without checking (`SKILL.md:97`)
- **MEDIUM** SECURITY/Workflow instructs to retain a receipt including SQL, returned rows, and the agent's steps (reasoning) without an explicit user-facing warning about potential sensitive data capture or privacy implications. (SQP-2): Output Handling: Workflow instructs to retain a receipt including SQL, returned rows, and the agent's steps (reasoning) without an explicit user-facing warning about potential sensitive data capture or privacy implications. (`references/query-validation.md:81`)
- **LOW** QUALITY/quality_discoverability: Description very long (274 chars, recommend 50-150) (`skills/nvidia-ontology-query/SKILL.md`)
- **LOW** SECURITY/Mentions API tokens and environment variable key names without a user-facing warning about handling secrets safely. (SQP-2): Output Handling: Mentions API tokens and environment variable key names without a user-facing warning about handling secrets safely. (`references/stack.md:14`)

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
