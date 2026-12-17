# Skill Benchmark: doca-pipeline-language-developer-tools

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `doca-pipeline-language-developer-tools`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 5 evaluation tasks (3 positive, 2 negative)
- Dataset digest: `sha256:59ad94286a64ed27c7524d638960edcabb6d5117f43d094ba93f37e63a51cfe2` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_103143_8338_9e58e757db08`
- Source digest: `sha256:a53843391581e3c228bdca364515eade8139a4fe440bb35e903463cff95f92e0` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| doca-pipeline-language-developer-tools | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-pipeline-language-developer-tools | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-pipeline-language-developer-tools | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-pipeline-language-developer-tools | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-pipeline-language-developer-tools | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `doca-pipeline-language-developer-tools`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 91.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 88.0% → 100.0% (+12.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 51.7% → 80.0% (+28.3 points) |
| Efficiency | 81.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 82.7% → 89.7% (+7.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 326,478 | 243,108 | +83,370 | +34.29% | skill 5/5; base 5/5 |
| codex | doca-pipeline-language-developer-tools.explicit-positive.v1 | 91,857 | 49,768 | +42,089 | +84.57% | skill 1/1; base 1/1 |
| codex | doca-pipeline-language-developer-tools.implicit-positive.v1 | 70,700 | 30,368 | +40,332 | +132.81% | skill 1/1; base 1/1 |
| codex | doca-pipeline-language-developer-tools.implicit-positive.v2 | 103,501 | 38,728 | +64,773 | +167.25% | skill 1/1; base 1/1 |
| codex | doca-pipeline-language-developer-tools.negative.v1 | 30,211 | 76,462 | -46,251 | -60.49% | skill 1/1; base 1/1 |
| codex | doca-pipeline-language-developer-tools.negative.v2 | 30,209 | 47,782 | -17,573 | -36.78% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 326,478 | 243,108 | +83,370 | +34.29% | skill 5/5; base 5/5 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 23 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 5 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and SKILL.md and TASKS.md:
  "# DOCA Pipeline Language Developer Tools — Capabilities" in CAPABILITIES.md (lines 1-19)
  vs "## Pattern overview" in CAPABILITIES.md (lines 20-50)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 52-62)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 63-70)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 75-82)
  vs "## Version compatibility" in CAPABILITIES.md (lines 108-118)
  vs "## Scope boundaries" in SKILL.md (lines 5-17)
  vs "## Examples" in SKILL.md (lines 18-33)
  vs "## Quick facts" in SKILL.md (lines 34-73)
  vs "## Instructions" in SKILL.md (lines 74-104)
  vs "## Example questions this skill answers well" in SKILL.md (lines 105-135)
  vs "## When to load this skill" in SKILL.md (lines 136-162)
  vs "## What this skill provides" in SKILL.md (lines 163-191)
  vs "## Loading order" in SKILL.md (lines 215-226)
  vs "## Related skills" in SKILL.md (lines 227-250)
  vs "## debug" in TASKS.md (lines 79-132)
  vs "## Command appendix" in TASKS.md (lines 264-298)
  vs "## Cross-cutting" in TASKS.md (lines 299-318) (`CAPABILITIES.md:1`)
- **MEDIUM** QUALITY/quality_discoverability: Description uses first/second person (`skills/tools/doca-pipeline-language-developer-tools/SKILL.md`)
- **MEDIUM** SCHEMA/metadata_key_style: Metadata key 'doca_version' is not kebab-case (`skills/tools/doca-pipeline-language-developer-tools/SKILL.md`)
- **MEDIUM** SCHEMA/folder_hierarchy: Unexpected nesting depth for general skill (`skills/tools/doca-pipeline-language-developer-tools`)
- **MEDIUM** SECURITY/Trigger guidance includes an overly broad/ambiguous activation condition: 'Trigger even when the user does not explicitly mention "DPL Developer Tools"' with examples but no clear constraints or negative examples, increasing risk of unintended invocation for generic 'inspect/debug/visualize' phrasings. (SQP-1): Trigger Abuse: Trigger guidance includes an overly broad/ambiguous activation condition: 'Trigger even when the user does not explicitly mention "DPL Developer Tools"' with examples but no clear constraints or negative examples, increasing risk of unintended invocation for generic 'inspect/debug/visualize' phrasings. (`SKILL.md:12`)
- 19 additional finding(s) are available in the full evaluation artifacts.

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
