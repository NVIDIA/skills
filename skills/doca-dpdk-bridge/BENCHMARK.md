# Skill Benchmark: doca-dpdk-bridge

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `doca-dpdk-bridge`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (3 positive, 1 negative)
- Dataset digest: `sha256:2e3b339ce0d81c95721199325ff9f411e89169112954b5d45da6cd83ace7750e` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_091547_3628_d352ad955b0d`
- Source digest: `sha256:a1d7ac1f08e877a8b82eadc9c6d74f3e68d25a5deefeae5461c889560be667d6` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| doca-dpdk-bridge | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-dpdk-bridge | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-dpdk-bridge | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-dpdk-bridge | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-dpdk-bridge | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `doca-dpdk-bridge`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 86.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 63.6% → 63.6% (±0.0 points) |
| Efficiency | 73.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 81.0% → 83.2% (+2.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 411,658 | 202,866 | +208,792 | +102.92% | skill 4/4; base 4/4 |
| codex | doca-dpdk-bridge.explicit-positive.v1 | 131,871 | 52,697 | +79,174 | +150.24% | skill 1/1; base 1/1 |
| codex | doca-dpdk-bridge.implicit-positive.v1 | 135,648 | 38,993 | +96,655 | +247.88% | skill 1/1; base 1/1 |
| codex | doca-dpdk-bridge.implicit-positive.v2 | 104,647 | 63,728 | +40,919 | +64.21% | skill 1/1; base 1/1 |
| codex | doca-dpdk-bridge.negative.v1 | 39,492 | 47,448 | -7,956 | -16.77% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 411,658 | 202,866 | +208,792 | +102.92% | skill 4/4; base 4/4 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 24 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and SKILL.md and TASKS.md:
  "# DOCA DPDK Bridge capabilities, version overlay, errors, observability, safety" in CAPABILITIES.md (lines 1-19)
  vs "## Pattern overview" in CAPABILITIES.md (lines 24-30)
  vs "## Pattern overview" in CAPABILITIES.md (lines 32-48)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 62-66)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 71-76)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 77-80)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 81-88)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 105-111)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 112-117)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 118-128)
  vs "## Version compatibility" in CAPABILITIES.md (lines 142-179)
  vs "## Error taxonomy" in CAPABILITIES.md (lines 187-194)
  vs "## Error taxonomy" in CAPABILITIES.md (lines 195-203)
  vs "## Safety policy" in CAPABILITIES.md (lines 256-260)
  vs "## Safety policy" in CAPABILITIES.md (lines 264-273)
  vs "## Safety policy" in CAPABILITIES.md (lines 278-287)
  vs "## Examples" in SKILL.md (lines 5-12)
  vs "## Instructions" in SKILL.md (lines 13-41)
  vs "## Example questions this skill answers well" in SKILL.md (lines 42-83)
  vs "## Audience" in SKILL.md (lines 84-110)
  vs "## When to load this skill" in SKILL.md (lines 111-144)
  vs "## What this skill provides" in SKILL.md (lines 145-180)
  vs "## Loading order" in SKILL.md (lines 212-235)
  vs "## Related skills" in SKILL.md (lines 236-282)
  vs "# DOCA DPDK Bridge workflows" in TASKS.md (lines 1-34)
  vs "## configure" in TASKS.md (lines 36-40)
  vs "## configure" in TASKS.md (lines 42-125)
  vs "## build" in TASKS.md (lines 131-133)
  vs "## build" in TASKS.md (lines 134-140)
  vs "## build" in TASKS.md (lines 141-148)
  vs "## run" in TASKS.md (lines 187-242)
  vs "## test" in TASKS.md (lines 244-246)
  vs "## test" in TASKS.md (lines 257-294)
  vs "## test" in TASKS.md (lines 296-302)
  vs "## debug" in TASKS.md (lines 318-321)
  vs "## debug" in TASKS.md (lines 329-342)
  vs "## debug" in TASKS.md (lines 344-365)
  vs "## debug" in TASKS.md (lines 367-384)
  vs "## Deferred task verbs" in TASKS.md (lines 406-442)
  vs "## Command appendix" in TASKS.md (lines 474-486) (`CAPABILITIES.md:1`)
- **MEDIUM** QUALITY/quality_discoverability: Description uses first/second person (`skills/libs/doca-dpdk-bridge/SKILL.md`)
- **MEDIUM** SCHEMA/metadata_key_style: Metadata key 'doca_version' is not kebab-case (`skills/libs/doca-dpdk-bridge/SKILL.md`)
- **MEDIUM** SCHEMA/folder_hierarchy: Unexpected nesting depth for general skill (`skills/libs/doca-dpdk-bridge`)
- **MEDIUM** SECURITY/skillspector_execution_failure: skillspector scan did not execute reliably (agent-control analysis limitation): TASKS.md [static; static_parse_limit; analyzers=static_patterns_tool_misuse]: A security-relevant expression could not be fully resolved by the bounded static parser. SkillSpector could not determine this command or code fragment's boundaries. Check: expansion boundary; location: reported source range; unchecked scope: expression. Relevant parser input not fully checked. (`.`)
- 20 additional finding(s) are available in the full evaluation artifacts.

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
