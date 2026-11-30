# Skill Benchmark: doca-telemetry

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `doca-telemetry`
- Validation status: `passed`
- Evaluation date: 2026-11-29
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (3 positive, 1 negative)
- Dataset digest: `sha256:70e265d586a768580828bb54df47441590e24c64d1bf6baa15a2f9c5792734b0` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261129_192014_7465_f595293b37f7`
- Source digest: `sha256:f4e82930dcfb7bff347f235013d0bb5cc9b3fc3bf5d1b2889ceb203059b10f19` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| doca-telemetry | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-telemetry | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-telemetry | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-telemetry | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-telemetry | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `doca-telemetry`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 94.9% — baseline ran, but no comparable score was available; uplift unavailable | 92.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 45.0% → 100.0% (+55.0 points) | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 100.0% — baseline ran, but no comparable score was available; uplift unavailable | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 37.5% → 93.8% (+56.3 points) | 93.8% → 100.0% (+6.2 points) |
| Efficiency | 80.8% — baseline ran, but no comparable score was available; uplift unavailable | 68.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 98.4% → 92.5% (-5.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 85.0% → 84.5% (-0.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 933,811 | 323,307 | +610,504 | +188.83% | skill 4/4; base 4/4 |
| claude-code | doca-telemetry.explicit-positive.v1 | 305,576 | 108,132 | +197,444 | +182.60% | skill 1/1; base 1/1 |
| claude-code | doca-telemetry.implicit-positive.v1 | 166,007 | 72,453 | +93,554 | +129.12% | skill 1/1; base 1/1 |
| claude-code | doca-telemetry.implicit-positive.v2 | 309,157 | 71,455 | +237,702 | +332.66% | skill 1/1; base 1/1 |
| claude-code | doca-telemetry.negative.v1 | 153,071 | 71,267 | +81,804 | +114.79% | skill 1/1; base 1/1 |
| codex | All cases | 384,570 | 196,570 | +188,000 | +95.64% | skill 4/4; base 4/4 |
| codex | doca-telemetry.explicit-positive.v1 | 126,435 | 89,203 | +37,232 | +41.74% | skill 1/1; base 1/1 |
| codex | doca-telemetry.implicit-positive.v1 | 93,473 | 39,008 | +54,465 | +139.63% | skill 1/1; base 1/1 |
| codex | doca-telemetry.implicit-positive.v2 | 130,343 | 32,398 | +97,945 | +302.32% | skill 1/1; base 1/1 |
| codex | doca-telemetry.negative.v1 | 34,319 | 35,961 | -1,642 | -4.57% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,318,381 | 519,877 | +798,504 | +153.59% | skill 8/8; base 8/8 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 15 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 3 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and SKILL.md and TASKS.md and references/details.md:
  "# DOCA Telemetry capabilities, version overlay, errors, observability, safety" in CAPABILITIES.md (lines 1-27)
  vs "## Pattern overview" in CAPABILITIES.md (lines 33-40)
  vs "## Pattern overview" in CAPABILITIES.md (lines 42-57)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 64-70)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 74-77)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 126-129)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 130-134)
  vs "## Safety policy" in CAPABILITIES.md (lines 331-335)
  vs "## Safety policy" in CAPABILITIES.md (lines 336-354)
  vs "## Deferred topic boundaries" in CAPABILITIES.md (lines 360-397)
  vs "## Examples" in SKILL.md (lines 5-48)
  vs "## Instructions" in SKILL.md (lines 64-71)
  vs "## Instructions" in SKILL.md (lines 75-99)
  vs "## Audience" in SKILL.md (lines 106-136)
  vs "## When to load this skill" in SKILL.md (lines 137-194)
  vs "## What this skill provides" in SKILL.md (lines 195-233)
  vs "## Loading order" in SKILL.md (lines 234-262)
  vs "## Related skills" in SKILL.md (lines 264-323)
  vs "# DOCA Telemetry per-domain hardware-counter-reader workflows" in TASKS.md (lines 1-40)
  vs "## configure" in TASKS.md (lines 42-44)
  vs "## configure" in TASKS.md (lines 46-131)
  vs "## modify" in TASKS.md (lines 179-185)
  vs "## run" in TASKS.md (lines 196-250)
  vs "## Example questions this skill answers well" in references/details.md (lines 10-83)
  vs "## What this skill deliberately does not ship" in references/details.md (lines 87-131) (`CAPABILITIES.md:1`)
- **MEDIUM** DUPLICATE/duplicate: Duplicate content found within CAPABILITIES.md:
  "## Capabilities and modes" in CAPABILITIES.md (lines 93-95)
  vs "## Observability" in CAPABILITIES.md (lines 282-289) (`CAPABILITIES.md:93`)
- **MEDIUM** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and references/details.md:
  "## Pattern overview" in CAPABILITIES.md (lines 29-32)
  vs "## Example questions this skill answers well" in references/details.md (lines 6-9) (`CAPABILITIES.md:29`)
- **MEDIUM** QUALITY/quality_discoverability: Description uses first/second person (`skills/libs/doca-telemetry/SKILL.md`)
- **MEDIUM** QUALITY/quality_efficiency: Deeply nested references in details.md (`skills/libs/doca-telemetry/SKILL.md`)
- 13 additional finding(s) are available in the full evaluation artifacts.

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
