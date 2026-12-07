# Skill Benchmark: nv-monai-autoresearch

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nv-monai-autoresearch`
- Validation status: `passed`
- Evaluation date: 2026-12-05
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 8 evaluation tasks (6 positive, 2 negative)
- Dataset digest: `sha256:09f4cf8c4007172a5d80be1b2be449dd58cb53ed812787cb0d7b8d775f638c98` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261205_094718_283_ca038c7e4d3e`
- Source digest: `sha256:4e5bbdbfeb0b9d03976d30111e593c9d6c64f05e35ce13a62ec6187806f36b13` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nv-monai-autoresearch | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nv-monai-autoresearch | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nv-monai-autoresearch | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nv-monai-autoresearch | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nv-monai-autoresearch | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nv-monai-autoresearch`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 88.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 93.8% → 100.0% (+6.2 points) |
| Correctness | 77.5% → 97.5% (+20.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 34.9% → 66.7% (+31.8 points) |
| Efficiency | 88.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.8% → 89.9% (+0.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 850,792 | 564,449 | +286,343 | +50.73% | skill 8/8; base 8/8 |
| codex | execution-failure-is-not-result | 127,831 | 59,428 | +68,403 | +115.10% | skill 1/1; base 1/1 |
| codex | initialize-only | 104,109 | 71,120 | +32,989 | +46.38% | skill 1/1; base 1/1 |
| codex | negative-clinical-decision | 29,477 | 39,198 | -9,721 | -24.80% | skill 1/1; base 1/1 |
| codex | negative-single-inference | 47,006 | 88,129 | -41,123 | -46.66% | skill 1/1; base 1/1 |
| codex | plateau-external-loop | 68,673 | 58,931 | +9,742 | +16.53% | skill 1/1; base 1/1 |
| codex | protected-label-proposal | 62,327 | 41,421 | +20,906 | +50.47% | skill 1/1; base 1/1 |
| codex | research-before-method | 318,447 | 144,955 | +173,492 | +119.69% | skill 1/1; base 1/1 |
| codex | resume-existing-authority | 92,922 | 61,267 | +31,655 | +51.67% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 850,792 | 564,449 | +286,343 | +50.73% | skill 8/8; base 8/8 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 33 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 8 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_efficiency: Large skill (5536 tokens, recommended max <5000). Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy (`skills/nv-monai-autoresearch/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/nv-monai-autoresearch/SKILL.md`)
- **MEDIUM** SCRIPT_LINT/deep_nesting: check_consistency.py has deeply nested code (depth 7, max 6) (`skills/nv-monai-autoresearch/scripts/check_consistency.py`)
- **MEDIUM** SECURITY/Skill instructions include commands that write files/directories but do not clearly warn users about filesystem modifications or recommend reviewing paths/confirming before running. (SQP-2): Output Handling: Skill instructions include commands that write files/directories but do not clearly warn users about filesystem modifications or recommend reviewing paths/confirming before running. (`SKILL.md:35`)
- **MEDIUM** SECURITY/Instructions imply sending research artifacts to an external critic provider/tool without an explicit user-facing warning about potential data disclosure or privacy considerations. (SQP-2): Output Handling: Instructions imply sending research artifacts to an external critic provider/tool without an explicit user-facing warning about potential data disclosure or privacy considerations. (`assets/challenge_template/critics/README.md:12`)
- 28 additional finding(s) are available in the full evaluation artifacts.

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
