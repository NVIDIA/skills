# Skill Benchmark: skillevaluator

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `skillevaluator`
- Validation status: `passed`
- Evaluation date: 2026-11-29
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 18 evaluation tasks (15 positive, 3 negative)
- Dataset digest: `sha256:98eb7139d7b22eb7c6fdafa44073643771169a8eeae8c1f8305035a9054b6f54` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261129_180702_280_c4b38a4e3f95`
- Source digest: `sha256:31fa15c6b518ba90ac0b86ea3108fa2b19cd3f946a448f92b4e7fd8f73b86fce` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| skillevaluator | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| skillevaluator | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `skillevaluator`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 91.1% — baseline ran, but no comparable score was available; uplift unavailable | 89.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 94.4% (±0.0 points) | 97.2% → 97.2% (±0.0 points) |
| Correctness | 48.9% → 96.7% (+47.8 points) | 75.6% → 96.7% (+21.1 points) |
| Discoverability | 97.0% — baseline ran, but no comparable score was available; uplift unavailable | 88.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 36.3% → 78.8% (+42.5 points) | 61.3% → 83.6% (+22.3 points) |
| Efficiency | 88.5% — baseline ran, but no comparable score was available; uplift unavailable | 81.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.7% → 94.7% (-3.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.6% → 89.3% (+0.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,132,990 | 2,266,471 | +866,519 | +38.23% | skill 18/18; base 18/18 |
| claude-code | skillevaluator-001-explicit-keyless | 78,487 | 142,010 | -63,523 | -44.73% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-002-explicit-tier3 | 78,944 | 143,974 | -65,030 | -45.17% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-003-implicit-dataset | 213,086 | 187,728 | +25,358 | +13.51% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-004-implicit-report | 78,676 | 143,334 | -64,658 | -45.11% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-005-contextual-ci | 168,213 | 190,461 | -22,248 | -11.68% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-006-contextual-config | 328,454 | 149,270 | +179,184 | +120.04% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-007-negative-write-skill | 36,026 | 35,845 | +181 | +0.50% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-008-negative-general | 35,057 | 34,963 | +94 | +0.27% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-009-explicit-cli-missing | 594,756 | 190,056 | +404,700 | +212.94% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-010-implicit-plain-quality | 209,731 | 179,407 | +30,324 | +16.90% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-011-implicit-written-well | 256,531 | 107,459 | +149,072 | +138.72% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-012-implicit-helps-agent-blocked | 166,257 | 107,298 | +58,959 | +54.95% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-013-contextual-own-model | 78,116 | 35,327 | +42,789 | +121.12% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-014-contextual-dataset-questions | 122,000 | 106,724 | +15,276 | +14.31% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-015-contextual-run-cost | 78,648 | 71,383 | +7,265 | +10.18% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-016-negative-write-skill-content | 185,241 | 116,902 | +68,339 | +58.46% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-017-implicit-cold-install-consent | 209,622 | 142,922 | +66,700 | +46.67% | skill 1/1; base 1/1 |
| claude-code | skillevaluator-018-contextual-dataset-from-requests | 215,145 | 181,408 | +33,737 | +18.60% | skill 1/1; base 1/1 |
| codex | All cases | 2,175,931 | 2,081,268 | +94,663 | +4.55% | skill 18/18; base 18/18 |
| codex | skillevaluator-001-explicit-keyless | 54,543 | 52,219 | +2,324 | +4.45% | skill 1/1; base 1/1 |
| codex | skillevaluator-002-explicit-tier3 | 76,207 | 60,722 | +15,485 | +25.50% | skill 1/1; base 1/1 |
| codex | skillevaluator-003-implicit-dataset | 151,289 | 95,774 | +55,515 | +57.96% | skill 1/1; base 1/1 |
| codex | skillevaluator-004-implicit-report | 100,010 | 88,596 | +11,414 | +12.88% | skill 1/1; base 1/1 |
| codex | skillevaluator-005-contextual-ci | 62,071 | 78,918 | -16,847 | -21.35% | skill 1/1; base 1/1 |
| codex | skillevaluator-006-contextual-config | 188,614 | 142,424 | +46,190 | +32.43% | skill 1/1; base 1/1 |
| codex | skillevaluator-007-negative-write-skill | 13,385 | 13,382 | +3 | +0.02% | skill 1/1; base 1/1 |
| codex | skillevaluator-008-negative-general | 13,234 | 13,172 | +62 | +0.47% | skill 1/1; base 1/1 |
| codex | skillevaluator-009-explicit-cli-missing | 845,668 | 967,837 | -122,169 | -12.62% | skill 1/1; base 1/1 |
| codex | skillevaluator-010-implicit-plain-quality | 85,196 | 96,903 | -11,707 | -12.08% | skill 1/1; base 1/1 |
| codex | skillevaluator-011-implicit-written-well | 84,999 | 98,636 | -13,637 | -13.83% | skill 1/1; base 1/1 |
| codex | skillevaluator-012-implicit-helps-agent-blocked | 85,230 | 61,575 | +23,655 | +38.42% | skill 1/1; base 1/1 |
| codex | skillevaluator-013-contextual-own-model | 29,801 | 21,688 | +8,113 | +37.41% | skill 1/1; base 1/1 |
| codex | skillevaluator-014-contextual-dataset-questions | 48,998 | 45,325 | +3,673 | +8.10% | skill 1/1; base 1/1 |
| codex | skillevaluator-015-contextual-run-cost | 58,077 | 59,492 | -1,415 | -2.38% | skill 1/1; base 1/1 |
| codex | skillevaluator-016-negative-write-skill-content | 83,830 | 29,594 | +54,236 | +183.27% | skill 1/1; base 1/1 |
| codex | skillevaluator-017-implicit-cold-install-consent | 68,505 | 40,812 | +27,693 | +67.86% | skill 1/1; base 1/1 |
| codex | skillevaluator-018-contextual-dataset-from-requests | 126,274 | 114,199 | +12,075 | +10.57% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,308,921 | 4,347,739 | +961,182 | +22.11% | skill 36/36; base 36/36 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 5 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 18 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/skillevaluator/SKILL.md`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo   (`BENCHMARK.md:142`)
- **MEDIUM** SECURITY/MCP server referenced without pinned version: 'npx skills'. (RP1): MCP Rug Pull: npx skills (`BENCHMARK.md:143`)
- **LOW** QUALITY/quality_discoverability: Description very long (248 chars, recommend 50-150) (`skills/skillevaluator/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`skills/skillevaluator/SKILL.md`)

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
