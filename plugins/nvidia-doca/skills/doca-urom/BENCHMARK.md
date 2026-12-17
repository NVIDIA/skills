# Skill Benchmark: doca-urom

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `doca-urom`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (3 positive, 1 negative)
- Dataset digest: `sha256:87fbdd7c0e506c827bc587190107594c3d77c49fca0aa35dcabbca82303c8ef7` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_095036_5844_1c814c436d3f`
- Source digest: `sha256:f35cc7e8e9d1ebad55533e3dcc76fc1acc4c8f3fae05aba5973d46be37ea7007` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| doca-urom | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-urom | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-urom | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-urom | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-urom | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `doca-urom`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 94.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) |
| Correctness | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 79.2% → 100.0% (+20.8 points) |
| Efficiency | 75.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 78.0% → 85.1% (+7.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 374,336 | 425,462 | -51,126 | -12.02% | skill 4/4; base 4/4 |
| codex | doca-urom.explicit-positive.v1 | 130,821 | 278,007 | -147,186 | -52.94% | skill 1/1; base 1/1 |
| codex | doca-urom.implicit-positive.v1 | 93,971 | 56,242 | +37,729 | +67.08% | skill 1/1; base 1/1 |
| codex | doca-urom.implicit-positive.v2 | 97,754 | 60,539 | +37,215 | +61.47% | skill 1/1; base 1/1 |
| codex | doca-urom.negative.v1 | 51,790 | 30,674 | +21,116 | +68.84% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 374,336 | 425,462 | -51,126 | -12.02% | skill 4/4; base 4/4 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 18 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and SKILL.md and TASKS.md:
  "## Pattern overview" in CAPABILITIES.md (lines 24-31)
  vs "## Pattern overview" in CAPABILITIES.md (lines 33-62)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 80-83)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 84-91)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 105-108)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 152-164)
  vs "## Version compatibility" in CAPABILITIES.md (lines 181-191)
  vs "## Error taxonomy" in CAPABILITIES.md (lines 199-206)
  vs "## Safety policy" in CAPABILITIES.md (lines 276-286)
  vs "## Safety policy" in CAPABILITIES.md (lines 289-296)
  vs "## Deferred topic boundaries" in CAPABILITIES.md (lines 337-382)
  vs "## Examples" in SKILL.md (lines 5-12)
  vs "## Instructions" in SKILL.md (lines 13-46)
  vs "## Example questions this skill answers well" in SKILL.md (lines 47-106)
  vs "## Audience" in SKILL.md (lines 107-129)
  vs "## When to load this skill" in SKILL.md (lines 130-165)
  vs "## What this skill provides" in SKILL.md (lines 166-200)
  vs "## Related skills" in SKILL.md (lines 259-306)
  vs "## configure" in TASKS.md (lines 28-33)
  vs "## configure" in TASKS.md (lines 35-140)
  vs "## modify" in TASKS.md (lines 192-200)
  vs "## run" in TASKS.md (lines 217-266)
  vs "## test" in TASKS.md (lines 334-341)
  vs "## debug" in TASKS.md (lines 383-406)
  vs "## debug" in TASKS.md (lines 408-428)
  vs "## Command appendix" in TASKS.md (lines 526-537) (`CAPABILITIES.md:24`)
- **MEDIUM** SCHEMA/metadata_key_style: Metadata key 'doca_version' is not kebab-case (`skills/libs/doca-urom/SKILL.md`)
- **MEDIUM** SCHEMA/folder_hierarchy: Unexpected nesting depth for general skill (`skills/libs/doca-urom`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without checking (`BENCHMARK.md:118`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without checking (`BENCHMARK.md:119`)
- 14 additional finding(s) are available in the full evaluation artifacts.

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
