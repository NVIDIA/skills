# Skill Benchmark: doca-devemu

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `doca-devemu`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (3 positive, 1 negative)
- Dataset digest: `sha256:62cd868d47f351cda06e46c13a3742966802d92d47116fb669443f68c9211b23` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261208_090539_3115_f3f6ca390456`
- Source digest: `sha256:4c17551ebc48325298473c24a9e4b94910e0b61ea52b2b9d0c39655453b4a4e8` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| doca-devemu | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-devemu | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-devemu | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-devemu | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| doca-devemu | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `doca-devemu`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 84.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 87.5% (±0.0 points) |
| Correctness | 100.0% → 95.0% (-5.0 points) |
| Discoverability | 86.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 89.6% → 95.8% (+6.2 points) |
| Efficiency | 58.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 71.2% → 71.2% (±0.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 966,324 | 494,852 | +471,472 | +95.28% | skill 4/4; base 4/4 |
| codex | doca-devemu.explicit-positive.v1 | 379,994 | 293,261 | +86,733 | +29.58% | skill 1/1; base 1/1 |
| codex | doca-devemu.implicit-positive.v1 | 420,995 | 106,358 | +314,637 | +295.83% | skill 1/1; base 1/1 |
| codex | doca-devemu.implicit-positive.v2 | 75,869 | 30,500 | +45,369 | +148.75% | skill 1/1; base 1/1 |
| codex | doca-devemu.negative.v1 | 89,466 | 64,733 | +24,733 | +38.21% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 966,324 | 494,852 | +471,472 | +95.28% | skill 4/4; base 4/4 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 22 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 4 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and TASKS.md:
  "## Observability" in CAPABILITIES.md (lines 325-332)
  vs "## Observability" in CAPABILITIES.md (lines 341-350)
  vs "## Usage notes (DOCA 3.5)" in TASKS.md (lines 72-75) (`CAPABILITIES.md:325`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and SKILL.md and TASKS.md and references/details.md:
  "## Pattern overview" in CAPABILITIES.md (lines 30-37)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 74-77)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 78-86)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 94-103)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 114-115)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 119-123)
  vs "## Error taxonomy" in CAPABILITIES.md (lines 261-267)
  vs "## Observability" in CAPABILITIES.md (lines 291-324)
  vs "## Safety policy" in CAPABILITIES.md (lines 368-379)
  vs "## Safety policy" in CAPABILITIES.md (lines 383-389)
  vs "## Safety policy" in CAPABILITIES.md (lines 390-402)
  vs "## Safety policy" in CAPABILITIES.md (lines 428-436)
  vs "## Deferred topic boundaries" in CAPABILITIES.md (lines 451-509)
  vs "## Examples" in SKILL.md (lines 5-14)
  vs "## Instructions" in SKILL.md (lines 15-51)
  vs "## Audience" in SKILL.md (lines 52-84)
  vs "## When to load this skill" in SKILL.md (lines 85-127)
  vs "## What this skill provides" in SKILL.md (lines 128-167)
  vs "## Loading order" in SKILL.md (lines 168-200)
  vs "## Related skills" in SKILL.md (lines 201-254)
  vs "## configure" in TASKS.md (lines 109-117)
  vs "## configure" in TASKS.md (lines 141-173)
  vs "## configure" in TASKS.md (lines 202-211)
  vs "## configure" in TASKS.md (lines 244-260)
  vs "## run" in TASKS.md (lines 359-362)
  vs "## run" in TASKS.md (lines 364-410)
  vs "## test" in TASKS.md (lines 420-426)
  vs "## test" in TASKS.md (lines 439-485)
  vs "## test" in TASKS.md (lines 487-494)
  vs "## debug" in TASKS.md (lines 534-558)
  vs "## debug" in TASKS.md (lines 583-615)
  vs "## Example questions this skill answers well" in references/details.md (lines 10-75)
  vs "## Related skills" in references/details.md (lines 125-176) (`CAPABILITIES.md:30`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and TASKS.md:
  "## Capabilities and modes" in CAPABILITIES.md (lines 109-109)
  vs "## Usage notes (DOCA 3.5)" in TASKS.md (lines 79-96) (`CAPABILITIES.md:109`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across CAPABILITIES.md and TASKS.md:
  "## Capabilities and modes" in CAPABILITIES.md (lines 124-130)
  vs "## Capabilities and modes" in CAPABILITIES.md (lines 131-134)
  vs "## configure" in TASKS.md (lines 221-233) (`CAPABILITIES.md:124`)
- **MEDIUM** QUALITY/quality_discoverability: Description uses first/second person (`skills/libs/doca-devemu/SKILL.md`)
- 21 additional finding(s) are available in the full evaluation artifacts.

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
