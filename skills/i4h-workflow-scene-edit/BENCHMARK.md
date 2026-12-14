# Skill Benchmark: i4h-workflow-scene-edit

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `i4h-workflow-scene-edit`
- Validation status: `passed`
- Evaluation date: 2026-12-13
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (12 positive)
- Dataset digest: `sha256:42dadec6f28d96e5ff10bb50cf1db8963e1b7fb83dbf7a5f3f18cf73bed56191` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261213_104605_288_319dd83d8289`
- Source digest: `sha256:2e9b5ab1da2fbdfca68f4f013e7ab4ab38a88eb6f9fbfbbe3097d2860534e25d` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| i4h-workflow-scene-edit | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-scene-edit | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-scene-edit | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-scene-edit | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-scene-edit | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `i4h-workflow-scene-edit`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 93.2% — baseline ran, but no comparable score was available; uplift unavailable | 88.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 38.3% → 96.7% (+58.4 points) | 23.3% → 86.7% (+63.4 points) |
| Discoverability | 97.9% — baseline ran, but no comparable score was available; uplift unavailable | 90.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 22.3% → 76.2% (+53.9 points) | 14.0% → 70.8% (+56.8 points) |
| Efficiency | 95.4% — baseline ran, but no comparable score was available; uplift unavailable | 94.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 95.5% → 90.7% (-4.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.1% → 89.3% (-3.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,825,418 | 1,344,043 | +481,375 | +35.82% | skill 12/12; base 12/12 |
| claude-code | i4h-workflow-scene-edit-compound-live-cadence | 133,952 | 75,489 | +58,463 | +77.45% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-deterministic-bake | 196,317 | 75,533 | +120,784 | +159.91% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-g1-head-camera-regression | 128,546 | 76,061 | +52,485 | +69.00% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-live-session-no-bake | 163,863 | 76,046 | +87,817 | +115.48% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-readme-add-modes | 120,100 | 78,209 | +41,891 | +53.56% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-readme-define-behavior | 168,471 | 476,308 | -307,837 | -64.63% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-readme-define-goal | 166,142 | 77,472 | +88,670 | +114.45% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-readme-g1-surgical-layout | 138,897 | 101,859 | +37,038 | +36.36% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-readme-robotic-instrument-reach | 135,378 | 76,423 | +58,955 | +77.14% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-reuse-known-scene-scale | 127,319 | 76,281 | +51,038 | +66.91% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-robotic-rl-policy-runner | 186,429 | 78,504 | +107,925 | +137.48% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-scene-edit-table-red-cube | 160,004 | 75,858 | +84,146 | +110.93% | skill 1/1; base 1/1 |
| codex | All cases | 1,253,573 | 732,578 | +520,995 | +71.12% | skill 12/12; base 12/12 |
| codex | i4h-workflow-scene-edit-compound-live-cadence | 95,577 | 82,957 | +12,620 | +15.21% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-deterministic-bake | 139,081 | 55,050 | +84,031 | +152.64% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-g1-head-camera-regression | 114,961 | 55,142 | +59,819 | +108.48% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-live-session-no-bake | 92,099 | 68,370 | +23,729 | +34.71% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-readme-add-modes | 104,642 | 41,827 | +62,815 | +150.18% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-readme-define-behavior | 83,438 | 83,369 | +69 | +0.08% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-readme-define-goal | 84,209 | 54,909 | +29,300 | +53.36% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-readme-g1-surgical-layout | 124,801 | 56,248 | +68,553 | +121.88% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-readme-robotic-instrument-reach | 122,595 | 55,281 | +67,314 | +121.77% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-reuse-known-scene-scale | 96,172 | 69,249 | +26,923 | +38.88% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-robotic-rl-policy-runner | 100,347 | 55,308 | +45,039 | +81.43% | skill 1/1; base 1/1 |
| codex | i4h-workflow-scene-edit-table-red-cube | 95,651 | 54,868 | +40,783 | +74.33% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 3,078,991 | 2,076,621 | +1,002,370 | +48.27% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 3 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** PII/gps_coordinates: GPS coordinates (location information) (`references/existing-scene-assets.md:22`)
- **MEDIUM** PII/gps_coordinates: GPS coordinates (location information) (`references/existing-scene-assets.md:23`)
- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`team-skills/holoscan/i4h-workflows/i4h-workflow-scene-edit/SKILL.md`)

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
