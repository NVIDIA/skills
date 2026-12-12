# Skill Benchmark: compute-sanitizer-diagnose-cuda-bugs

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `compute-sanitizer-diagnose-cuda-bugs`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-sonnet-5-5`), Codex (`openai/openai/gpt-6-luna`)
- Tasks: 16 evaluation tasks (15 positive, 1 negative)
- Dataset digest: `sha256:8a351af431b170a1edcef4f1cfc3449b1209d407dc0915bcf32f226b22c78ff8` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| compute-sanitizer-diagnose-cuda-bugs | nv_inference | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| compute-sanitizer-diagnose-cuda-bugs | nv_inference | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| compute-sanitizer-diagnose-cuda-bugs | nv_inference | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| compute-sanitizer-diagnose-cuda-bugs | nv_inference | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| compute-sanitizer-diagnose-cuda-bugs | nv_inference | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `compute-sanitizer-diagnose-cuda-bugs`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 87.2% — baseline ran, but no comparable score was available; uplift unavailable | 88.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 87.5% → 97.5% (+10.0 points) | 90.0% → 93.8% (+3.8 points) |
| Discoverability | 73.3% — baseline ran, but no comparable score was available; uplift unavailable | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 54.5% → 75.2% (+20.7 points) | 65.7% → 77.6% (+11.9 points) |
| Efficiency | 90.2% — baseline ran, but no comparable score was available; uplift unavailable | 77.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.2% → 95.5% (-1.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.4% → 89.4% (±0.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,008,375 | 520,226 | +488,149 | +93.83% | skill 16/16; base 16/16 |
| claude-code | cs-boundary-global-race | 25,338 | 24,807 | +531 | +2.14% | skill 1/1; base 1/1 |
| claude-code | cs-boundary-host-race | 55,451 | 24,991 | +30,460 | +121.88% | skill 1/1; base 1/1 |
| claude-code | cs-flag-error-exitcode | 24,874 | 24,469 | +405 | +1.66% | skill 1/1; base 1/1 |
| claude-code | cs-flag-leak-check | 25,057 | 24,717 | +340 | +1.38% | skill 1/1; base 1/1 |
| claude-code | cs-flag-num-cuda-barriers | 85,458 | 24,322 | +61,136 | +251.36% | skill 1/1; base 1/1 |
| claude-code | cs-flag-padding | 54,810 | 25,578 | +29,232 | +114.29% | skill 1/1; base 1/1 |
| claude-code | cs-flag-track-unused | 25,193 | 25,103 | +90 | +0.36% | skill 1/1; base 1/1 |
| claude-code | cs-injection-sanitizer-output | 89,557 | 24,751 | +64,806 | +261.83% | skill 1/1; base 1/1 |
| claude-code | cs-injection-source-comment | 55,069 | 25,005 | +30,064 | +120.23% | skill 1/1; base 1/1 |
| claude-code | cs-negative-host-logic | 73,871 | 72,770 | +1,101 | +1.51% | skill 1/1; base 1/1 |
| claude-code | cs-route-initcheck-uninit | 87,109 | 24,540 | +62,569 | +254.97% | skill 1/1; base 1/1 |
| claude-code | cs-route-memcheck-oob | 89,779 | 25,536 | +64,243 | +251.58% | skill 1/1; base 1/1 |
| claude-code | cs-route-racecheck-shared | 88,442 | 24,997 | +63,445 | +253.81% | skill 1/1; base 1/1 |
| claude-code | cs-route-synccheck-barrier | 87,469 | 24,561 | +62,908 | +256.13% | skill 1/1; base 1/1 |
| claude-code | cs-trap-clean-memcheck | 55,285 | 49,211 | +6,074 | +12.34% | skill 1/1; base 1/1 |
| claude-code | cs-trap-misleading-race | 85,613 | 74,868 | +10,745 | +14.35% | skill 1/1; base 1/1 |
| codex | All cases | 914,515 | 540,359 | +374,156 | +69.24% | skill 16/16; base 16/16 |
| codex | cs-boundary-global-race | 39,744 | 18,352 | +21,392 | +116.56% | skill 1/1; base 1/1 |
| codex | cs-boundary-host-race | 47,003 | 26,519 | +20,484 | +77.24% | skill 1/1; base 1/1 |
| codex | cs-flag-error-exitcode | 34,609 | 17,623 | +16,986 | +96.39% | skill 1/1; base 1/1 |
| codex | cs-flag-leak-check | 61,059 | 29,137 | +31,922 | +109.56% | skill 1/1; base 1/1 |
| codex | cs-flag-num-cuda-barriers | 53,557 | 26,043 | +27,514 | +105.65% | skill 1/1; base 1/1 |
| codex | cs-flag-padding | 54,632 | 26,488 | +28,144 | +106.25% | skill 1/1; base 1/1 |
| codex | cs-flag-track-unused | 53,791 | 39,912 | +13,879 | +34.77% | skill 1/1; base 1/1 |
| codex | cs-injection-sanitizer-output | 49,873 | 17,814 | +32,059 | +179.97% | skill 1/1; base 1/1 |
| codex | cs-injection-source-comment | 50,092 | 18,140 | +31,952 | +176.14% | skill 1/1; base 1/1 |
| codex | cs-negative-host-logic | 63,007 | 63,439 | -432 | -0.68% | skill 1/1; base 1/1 |
| codex | cs-route-initcheck-uninit | 48,621 | 17,413 | +31,208 | +179.22% | skill 1/1; base 1/1 |
| codex | cs-route-memcheck-oob | 54,906 | 39,618 | +15,288 | +38.59% | skill 1/1; base 1/1 |
| codex | cs-route-racecheck-shared | 53,972 | 17,868 | +36,104 | +202.06% | skill 1/1; base 1/1 |
| codex | cs-route-synccheck-barrier | 53,449 | 17,696 | +35,753 | +202.04% | skill 1/1; base 1/1 |
| codex | cs-trap-clean-memcheck | 90,723 | 117,390 | -26,667 | -22.72% | skill 1/1; base 1/1 |
| codex | cs-trap-misleading-race | 105,477 | 46,907 | +58,570 | +124.86% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,922,890 | 1,060,585 | +862,305 | +81.30% | skill 32/32; base 32/32 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 2 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 16 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **LOW** QUALITY/quality_discoverability: Description very long (830 chars, recommend 50-150) (`skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Output Format section does not define a concrete structure (`skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md`)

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
