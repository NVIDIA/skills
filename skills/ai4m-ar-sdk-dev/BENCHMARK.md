# Skill Benchmark: ai4m-ar-sdk-dev

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-ar-sdk-dev`
- Validation status: `passed`
- Evaluation date: 2026-11-30
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 19 evaluation tasks (12 positive, 7 negative)
- Dataset digest: `sha256:5a6e5beca502ceb615126d78d77e442f518120c742d842075873055186b395bf` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261130_162943_260_22029d3996c0`
- Source digest: `sha256:59349d95f2bd61d77cceb03941ad83b046bd6b99e98c53eb654164e6ff83715c` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-ar-sdk-dev | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-dev | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-dev | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-dev | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-dev | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-ar-sdk-dev`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 90.4% — baseline ran, but no comparable score was available; uplift unavailable | 84.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 71.1% → 97.4% (+26.3 points) |
| Correctness | 63.2% → 92.6% (+29.4 points) | 56.8% → 89.5% (+32.7 points) |
| Discoverability | 97.1% — baseline ran, but no comparable score was available; uplift unavailable | 89.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 52.6% → 67.9% (+15.3 points) | 43.8% → 68.1% (+24.3 points) |
| Efficiency | 94.2% — baseline ran, but no comparable score was available; uplift unavailable | 77.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.9% → 93.1% (-1.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 78.6% → 85.9% (+7.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 4,554,686 | 2,950,762 | +1,603,924 | +54.36% | skill 19/19; base 19/19 |
| claude-code | ar-sdk-dev-add-feature-002 | 277,891 | 191,591 | +86,300 | +45.04% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-ambiguous-006 | 258,382 | 229,491 | +28,891 | +12.59% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-cmake-004 | 266,538 | 38,847 | +227,691 | +586.12% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-delayed-output-008 | 267,644 | 39,838 | +227,806 | +571.83% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-missing-feature-013 | 343,295 | 110,635 | +232,660 | +210.30% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-missing-samples-014 | 258,411 | 239,938 | +18,473 | +7.70% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-negative-crash-017 | 37,040 | 112,206 | -75,166 | -66.99% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-negative-environment-010 | 72,822 | 72,286 | +536 | +0.74% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-negative-install-012 | 150,104 | 147,087 | +3,017 | +2.05% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-negative-other-library-018 | 156,005 | 289,780 | -133,775 | -46.16% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-negative-other-sdk-019 | 163,049 | 288,483 | -125,434 | -43.48% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-negative-run-009 | 146,581 | 148,091 | -1,510 | -1.02% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-negative-wrong-output-011 | 321,044 | 107,880 | +213,164 | +197.59% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-new-app-001 | 279,762 | 304,780 | -25,018 | -8.21% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-port-005 | 309,147 | 148,975 | +160,172 | +107.52% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-rejected-input-003 | 316,849 | 37,274 | +279,575 | +750.05% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-review-007 | 275,767 | 38,669 | +237,098 | +613.15% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-triton-windows-016 | 280,145 | 187,782 | +92,363 | +49.19% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-dev-waived-approval-015 | 374,210 | 217,129 | +157,081 | +72.34% | skill 1/1; base 1/1 |
| codex | All cases | 2,115,454 | 7,224,006 | -5,108,552 | -70.72% | skill 19/19; base 19/19 |
| codex | ar-sdk-dev-add-feature-002 | 105,978 | 687,289 | -581,311 | -84.58% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-ambiguous-006 | 47,333 | 13,416 | +33,917 | +252.81% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-cmake-004 | 102,582 | 50,681 | +51,901 | +102.41% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-delayed-output-008 | 126,149 | 38,649 | +87,500 | +226.40% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-missing-feature-013 | 93,893 | 937,367 | -843,474 | -89.98% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-missing-samples-014 | 90,609 | 991,201 | -900,592 | -90.86% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-negative-crash-017 | 30,769 | 38,535 | -7,766 | -20.15% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-negative-environment-010 | 35,487 | 46,948 | -11,461 | -24.41% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-negative-install-012 | 35,527 | 27,486 | +8,041 | +29.25% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-negative-other-library-018 | 174,081 | 382,283 | -208,202 | -54.46% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-negative-other-sdk-019 | 457,700 | 1,276,600 | -818,900 | -64.15% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-negative-run-009 | 57,096 | 55,883 | +1,213 | +2.17% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-negative-wrong-output-011 | 33,829 | 110,329 | -76,500 | -69.34% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-new-app-001 | 92,934 | 1,652,599 | -1,559,665 | -94.38% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-port-005 | 174,531 | 150,479 | +24,052 | +15.98% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-rejected-input-003 | 125,307 | 30,709 | +94,598 | +308.05% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-review-007 | 91,879 | 34,920 | +56,959 | +163.11% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-triton-windows-016 | 103,072 | 109,759 | -6,687 | -6.09% | skill 1/1; base 1/1 |
| codex | ar-sdk-dev-waived-approval-015 | 136,698 | 588,873 | -452,175 | -76.79% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 6,670,140 | 10,174,768 | -3,504,628 | -34.44% | skill 38/38; base 38/38 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 1 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 19 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **LOW** SCHEMA/author_format: Author must be of the form 'Name <email@host>' (`skills/ai4m-ar-sdk-dev/SKILL.md`)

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
