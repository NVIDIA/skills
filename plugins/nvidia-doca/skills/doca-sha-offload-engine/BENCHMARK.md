# Skill Benchmark: doca-sha-offload-engine

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `doca-sha-offload-engine`
- Validation status: `passed`
- Evaluation date: 2026-11-26
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (3 positive, 1 negative)
- Dataset digest: `sha256:377bcd727017434d29a46091021eadeed1b8a9725c80c997a230768e27b5f062` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| doca-sha-offload-engine | nv_inference | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-sha-offload-engine | nv_inference | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-sha-offload-engine | nv_inference | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-sha-offload-engine | nv_inference | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| doca-sha-offload-engine | nv_inference | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `doca-sha-offload-engine`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 96.4% — baseline ran, but no comparable score was available; uplift unavailable | 92.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 45.0% → 100.0% (+55.0 points) | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 100.0% — baseline ran, but no comparable score was available; uplift unavailable | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 37.5% → 100.0% (+62.5 points) | 93.8% → 93.8% (±0.0 points) |
| Efficiency | 82.1% — baseline ran, but no comparable score was available; uplift unavailable | 71.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 98.5% → 94.7% (-3.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.7% → 87.2% (+2.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 571,597 | 287,282 | +284,315 | +98.97% | skill 4/4; base 4/4 |
| claude-code | doca-sha-offload-engine.explicit-positive.v1 | 207,131 | 71,889 | +135,242 | +188.13% | skill 1/1; base 1/1 |
| claude-code | doca-sha-offload-engine.implicit-positive.v1 | 164,039 | 108,554 | +55,485 | +51.11% | skill 1/1; base 1/1 |
| claude-code | doca-sha-offload-engine.implicit-positive.v2 | 164,387 | 71,430 | +92,957 | +130.14% | skill 1/1; base 1/1 |
| claude-code | doca-sha-offload-engine.negative.v1 | 36,040 | 35,409 | +631 | +1.78% | skill 1/1; base 1/1 |
| codex | All cases | 272,809 | 172,124 | +100,685 | +58.50% | skill 4/4; base 4/4 |
| codex | doca-sha-offload-engine.explicit-positive.v1 | 76,975 | 75,241 | +1,734 | +2.30% | skill 1/1; base 1/1 |
| codex | doca-sha-offload-engine.implicit-positive.v1 | 80,085 | 35,022 | +45,063 | +128.67% | skill 1/1; base 1/1 |
| codex | doca-sha-offload-engine.implicit-positive.v2 | 80,777 | 34,800 | +45,977 | +132.12% | skill 1/1; base 1/1 |
| codex | doca-sha-offload-engine.negative.v1 | 34,972 | 27,061 | +7,911 | +29.23% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 844,406 | 459,406 | +385,000 | +83.80% | skill 8/8; base 8/8 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 14 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and SKILL.md and TASKS.md:
  "# DOCA SHA Offload Engine — Capabilities" in CAPABILITIES.md (lines 1-14)
  vs "## Pattern overview" in CAPABILITIES.md (lines 18-25)
  vs "## Pattern overview" in CAPABILITIES.md (lines 28-46)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 52-61)
  vs "### Algorithm-coverage matrix" in CAPABILITIES.md (lines 62-73)
  vs "### Engine vs library: selection rule" in CAPABILITIES.md (lines 74-86)
  vs "### Engine-load pattern (the documented surface)" in CAPABILITIES.md (lines 110-143)
  vs "## Version compatibility" in CAPABILITIES.md (lines 166-211)
  vs "## Error taxonomy" in CAPABILITIES.md (lines 213-215)
  vs "## Error taxonomy" in CAPABILITIES.md (lines 216-268)
  vs "## Observability" in CAPABILITIES.md (lines 275-329)
  vs "## Examples" in SKILL.md (lines 5-13)
  vs "## Quick answer (answer from this file)" in SKILL.md (lines 14-27)
  vs "## Instructions" in SKILL.md (lines 28-59)
  vs "## Example questions this skill answers well" in SKILL.md (lines 60-118)
  vs "## When to load this skill" in SKILL.md (lines 119-148)
  vs "## What this skill provides" in SKILL.md (lines 149-194)
  vs "## Loading order" in SKILL.md (lines 224-241)
  vs "## Related skills" in SKILL.md (lines 242-276)
  vs "## install" in TASKS.md (lines 16-60)
  vs "## configure" in TASKS.md (lines 61-107)
  vs "## build" in TASKS.md (lines 108-138)
  vs "## run" in TASKS.md (lines 191-235)
  vs "### Verification loop" in TASKS.md (lines 255-278)
  vs "## debug" in TASKS.md (lines 307-356)
  vs "## use" in TASKS.md (lines 357-396)
  vs "## Deferred task verbs" in TASKS.md (lines 397-419) (`CAPABILITIES.md:1`)
- **MEDIUM** SCHEMA/metadata_key_style: Metadata key 'doca_version' is not kebab-case (`skills/tools/doca-sha-offload-engine/SKILL.md`)
- **MEDIUM** SCHEMA/folder_hierarchy: Unexpected nesting depth for general skill (`skills/tools/doca-sha-offload-engine`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo        (`BENCHMARK.md:112`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo        (`BENCHMARK.md:113`)
- 10 additional finding(s) are available in the full evaluation artifacts.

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
