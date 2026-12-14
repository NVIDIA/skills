# Skill Benchmark: holoscan-install-source

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `holoscan-install-source`
- Validation status: `passed`
- Evaluation date: 2026-12-07
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 10 evaluation tasks (9 positive, 1 negative)
- Dataset digest: `sha256:8a8abe8ed60ecf22ceef09d3f8d7ae9114ed877459a04aeb31672bdd28fea391` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261207_153927_3435_c008cf79d61c`
- Source digest: `sha256:f2be91952f03c67527b179f43c763f72e239b395f2167a3aedc9f889434e626f` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| holoscan-install-source | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-source | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-source | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-source | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-source | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `holoscan-install-source`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 98.6% — baseline ran, but no comparable score was available; uplift unavailable | 84.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 88.0% → 100.0% (+12.0 points) | 78.0% → 94.0% (+16.0 points) |
| Discoverability | 100.0% — baseline ran, but no comparable score was available; uplift unavailable | 42.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 76.0% → 95.0% (+19.0 points) | 77.5% → 90.8% (+13.3 points) |
| Efficiency | 98.1% — baseline ran, but no comparable score was available; uplift unavailable | 96.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.2% → 96.2% (±0.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.4% → 92.6% (-0.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 792,854 | 1,746,684 | -953,830 | -54.61% | skill 10/10; base 10/10 |
| claude-code | holoscan-install-source-5x-001 | 64,306 | 122,458 | -58,152 | -47.49% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-002 | 65,381 | 92,268 | -26,887 | -29.14% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-003 | 66,320 | 93,571 | -27,251 | -29.12% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-004 | 202,965 | 757,719 | -554,754 | -73.21% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-005 | 65,788 | 125,040 | -59,252 | -47.39% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-006 | 65,986 | 123,402 | -57,416 | -46.53% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-007 | 65,730 | 123,783 | -58,053 | -46.90% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-008 | 64,655 | 152,072 | -87,417 | -57.48% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-009 | 66,326 | 93,530 | -27,204 | -29.09% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-source-5x-010 | 65,397 | 62,841 | +2,556 | +4.07% | skill 1/1; base 1/1 |
| codex | All cases | 254,498 | 182,357 | +72,141 | +39.56% | skill 10/10; base 10/10 |
| codex | holoscan-install-source-5x-001 | 29,886 | 13,929 | +15,957 | +114.56% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-002 | 13,856 | 13,802 | +54 | +0.39% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-003 | 29,248 | 13,951 | +15,297 | +109.65% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-004 | 65,832 | 56,890 | +8,942 | +15.72% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-005 | 14,267 | 14,098 | +169 | +1.20% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-006 | 14,227 | 13,997 | +230 | +1.64% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-007 | 14,097 | 13,955 | +142 | +1.02% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-008 | 29,330 | 13,916 | +15,414 | +110.76% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-009 | 29,501 | 13,941 | +15,560 | +111.61% | skill 1/1; base 1/1 |
| codex | holoscan-install-source-5x-010 | 14,254 | 13,878 | +376 | +2.71% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,047,352 | 1,929,041 | -881,689 | -45.71% | skill 20/20; base 20/20 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 8 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 10 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`team-skills/holoscan/holoscan-sdk/holoscan-install-source/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`team-skills/holoscan/holoscan-sdk/holoscan-install-source/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description doesn't mention WHEN to use this skill (`team-skills/holoscan/holoscan-sdk/holoscan-install-source/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`team-skills/holoscan/holoscan-sdk/holoscan-install-source/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`team-skills/holoscan/holoscan-sdk/holoscan-install-source/SKILL.md`)
- 3 additional finding(s) are available in the full evaluation artifacts.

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
