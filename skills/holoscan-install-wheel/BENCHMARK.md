# Skill Benchmark: holoscan-install-wheel

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `holoscan-install-wheel`
- Validation status: `passed`
- Evaluation date: 2026-12-07
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 9 evaluation tasks (8 positive, 1 negative)
- Dataset digest: `sha256:64c2ac8969ede777b1cafcb78eac9eba8b79d858d45688cad4f3afdf7dcce306` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261207_154523_4030_b0e08e89c33c`
- Source digest: `sha256:093ffdf35acbdaaf71a10c76d23a20323d6f1199cb1770da26e566e6ee694353` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| holoscan-install-wheel | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-wheel | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-wheel | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-wheel | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-install-wheel | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `holoscan-install-wheel`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 97.4% — baseline ran, but no comparable score was available; uplift unavailable | 82.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.4% → 94.4% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 75.6% → 100.0% (+24.4 points) | 73.3% → 86.7% (+13.4 points) |
| Discoverability | 100.0% — baseline ran, but no comparable score was available; uplift unavailable | 47.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 75.8% → 100.0% (+24.2 points) | 66.7% → 81.1% (+14.4 points) |
| Efficiency | 92.7% — baseline ran, but no comparable score was available; uplift unavailable | 96.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.4% → 95.7% (+1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.1% → 92.2% (-0.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 919,804 | 3,098,092 | -2,178,288 | -70.31% | skill 9/9; base 9/9 |
| claude-code | holoscan-install-wheel-5x-001 | 135,900 | 125,350 | +10,550 | +8.42% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-002 | 64,800 | 186,532 | -121,732 | -65.26% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-003 | 64,009 | 92,293 | -28,284 | -30.65% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-004 | 96,075 | 152,653 | -56,578 | -37.06% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-005 | 300,069 | 1,990,154 | -1,690,085 | -84.92% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-006 | 64,359 | 121,585 | -57,226 | -47.07% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-007 | 66,267 | 123,458 | -57,191 | -46.32% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-008 | 63,763 | 153,759 | -89,996 | -58.53% | skill 1/1; base 1/1 |
| claude-code | holoscan-install-wheel-5x-009 | 64,562 | 152,308 | -87,746 | -57.61% | skill 1/1; base 1/1 |
| codex | All cases | 233,518 | 174,902 | +58,616 | +33.51% | skill 9/9; base 9/9 |
| codex | holoscan-install-wheel-5x-001 | 14,490 | 14,083 | +407 | +2.89% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-002 | 14,269 | 13,885 | +384 | +2.77% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-003 | 14,465 | 14,058 | +407 | +2.90% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-004 | 13,838 | 13,909 | -71 | -0.51% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-005 | 57,762 | 62,661 | -4,899 | -7.82% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-006 | 29,694 | 14,209 | +15,485 | +108.98% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-007 | 30,149 | 14,234 | +15,915 | +111.81% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-008 | 29,420 | 13,966 | +15,454 | +110.65% | skill 1/1; base 1/1 |
| codex | holoscan-install-wheel-5x-009 | 29,431 | 13,897 | +15,534 | +111.78% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,153,322 | 3,272,994 | -2,119,672 | -64.76% | skill 18/18; base 18/18 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 9 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`team-skills/holoscan/holoscan-sdk/holoscan-install-wheel/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`team-skills/holoscan/holoscan-sdk/holoscan-install-wheel/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description doesn't mention WHEN to use this skill (`team-skills/holoscan/holoscan-sdk/holoscan-install-wheel/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`team-skills/holoscan/holoscan-sdk/holoscan-install-wheel/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`team-skills/holoscan/holoscan-sdk/holoscan-install-wheel/SKILL.md`)
- 2 additional finding(s) are available in the full evaluation artifacts.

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
