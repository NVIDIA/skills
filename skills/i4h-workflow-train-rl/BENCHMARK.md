# Skill Benchmark: i4h-workflow-train-rl

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `i4h-workflow-train-rl`
- Validation status: `passed`
- Evaluation date: 2026-12-13
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 10 evaluation tasks (10 positive)
- Dataset digest: `sha256:03a1cd42e9d57522e4f6173f0eb8fc28b0ba1846a8d5ce59731747d4f6a10227` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261213_104450_296_938acffdad52`
- Source digest: `sha256:b245a23e328026a8d8c1072385751136636f69ac9073b5dd00d7cdcba7b50443` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| i4h-workflow-train-rl | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-train-rl | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-train-rl | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-train-rl | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-train-rl | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `i4h-workflow-train-rl`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 96.7% — baseline ran, but no comparable score was available; uplift unavailable | 92.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 70.0% → 98.0% (+28.0 points) | 32.0% → 96.0% (+64.0 points) |
| Discoverability | 99.5% — baseline ran, but no comparable score was available; uplift unavailable | 92.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 51.7% → 89.3% (+37.6 points) | 24.7% → 77.9% (+53.2 points) |
| Efficiency | 96.6% — baseline ran, but no comparable score was available; uplift unavailable | 94.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.4% → 93.2% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.0% → 89.8% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,282,998 | 1,652,819 | -369,821 | -22.38% | skill 10/10; base 10/10 |
| claude-code | i4h-workflow-train-rl-liver-minimal-grasp-retract | 184,901 | 286,714 | -101,813 | -35.51% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-new-instrument-reach | 126,272 | 78,077 | +48,195 | +61.73% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-readme-export-instrument-reach | 120,608 | 127,494 | -6,886 | -5.40% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-readme-train-instrument-reach | 187,264 | 99,817 | +87,447 | +87.61% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-specialty-trocar-full-lifecycle | 90,528 | 155,399 | -64,871 | -41.74% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-specialty-trocar-pretrained-model | 121,959 | 130,568 | -8,609 | -6.59% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-specialty-ultrasound-full-lifecycle | 119,757 | 298,340 | -178,583 | -59.86% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-trocar-eval | 120,353 | 157,693 | -37,340 | -23.68% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-trocar-post-training | 121,362 | 125,830 | -4,468 | -3.55% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-train-rl-ultrasound-export | 89,994 | 192,887 | -102,893 | -53.34% | skill 1/1; base 1/1 |
| codex | All cases | 817,471 | 717,942 | +99,529 | +13.86% | skill 10/10; base 10/10 |
| codex | i4h-workflow-train-rl-liver-minimal-grasp-retract | 134,617 | 86,342 | +48,275 | +55.91% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-new-instrument-reach | 70,138 | 56,364 | +13,774 | +24.44% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-readme-export-instrument-reach | 70,976 | 55,122 | +15,854 | +28.76% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-readme-train-instrument-reach | 70,677 | 54,873 | +15,804 | +28.80% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-specialty-trocar-full-lifecycle | 93,536 | 83,706 | +9,830 | +11.74% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-specialty-trocar-pretrained-model | 71,887 | 90,440 | -18,553 | -20.51% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-specialty-ultrasound-full-lifecycle | 71,296 | 83,099 | -11,803 | -14.20% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-trocar-eval | 90,660 | 83,960 | +6,700 | +7.98% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-trocar-post-training | 72,060 | 55,089 | +16,971 | +30.81% | skill 1/1; base 1/1 |
| codex | i4h-workflow-train-rl-ultrasound-export | 71,624 | 68,947 | +2,677 | +3.88% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,100,469 | 2,370,761 | -270,292 | -11.40% | skill 20/20; base 20/20 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 1 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 10 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`team-skills/holoscan/i4h-workflows/i4h-workflow-train-rl/SKILL.md`)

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
