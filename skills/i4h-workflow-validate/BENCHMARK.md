# Skill Benchmark: i4h-workflow-validate

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `i4h-workflow-validate`
- Validation status: `passed`
- Evaluation date: 2026-12-17
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 14 evaluation tasks (14 positive)
- Dataset digest: `sha256:78f4fb7ae13489fc89cb64464771e6be50d555b8c61a3e8f604903a31a8c6e9b` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261217_012154_296_edad08b7ef78`
- Source digest: `sha256:607a16b8debfa4ea0ef0d2b6c6242408182c941ccf1f7c2ffefc68fa1dbbc7be` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| i4h-workflow-validate | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-validate | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-validate | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-validate | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| i4h-workflow-validate | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `i4h-workflow-validate`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 95.0% — baseline ran, but no comparable score was available; uplift unavailable | 92.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 96.4% → 100.0% (+3.6 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 57.1% → 100.0% (+42.9 points) | 85.7% → 98.6% (+12.9 points) |
| Discoverability | 93.4% — baseline ran, but no comparable score was available; uplift unavailable | 94.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 26.3% → 85.2% (+58.9 points) | 63.4% → 75.9% (+12.5 points) |
| Efficiency | 96.5% — baseline ran, but no comparable score was available; uplift unavailable | 95.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 93.9% → 93.0% (-0.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.9% → 90.2% (+6.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,540,479 | 2,386,058 | -845,579 | -35.44% | skill 14/14; base 14/14 |
| claude-code | i4h-workflow-validate-readme-new-env-rule-based-record | 89,951 | 225,493 | -135,542 | -60.11% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-locomanip-cart | 120,602 | 75,157 | +45,445 | +60.47% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-locomanip-tray | 119,904 | 74,438 | +45,466 | +61.08% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-new-checkpoint | 120,753 | 168,464 | -47,711 | -28.32% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-scissor-two | 119,115 | 402,356 | -283,241 | -70.40% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-trocar | 120,979 | 74,453 | +46,526 | +62.49% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-ultrasound | 119,446 | 101,466 | +17,980 | +17.72% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-robotic-instrument-reach | 57,951 | 77,353 | -19,402 | -25.08% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-recording-provenance | 145,968 | 197,474 | -51,506 | -26.08% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-endoluminal-demo | 114,184 | 186,977 | -72,793 | -38.93% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-endoluminal-total-segmentator | 114,633 | 76,477 | +38,156 | +49.89% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-scissor-policy | 120,054 | 124,973 | -4,919 | -3.94% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-table-scissor-three | 118,978 | 437,313 | -318,335 | -72.79% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-ultrasound-probe-reach | 57,961 | 163,664 | -105,703 | -64.59% | skill 1/1; base 1/1 |
| codex | All cases | 956,035 | 918,318 | +37,717 | +4.11% | skill 14/14; base 14/14 |
| codex | i4h-workflow-validate-readme-new-env-rule-based-record | 71,164 | 48,353 | +22,811 | +47.18% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-locomanip-cart | 49,457 | 56,852 | -7,395 | -13.01% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-locomanip-tray | 49,635 | 68,709 | -19,074 | -27.76% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-new-checkpoint | 71,035 | 80,794 | -9,759 | -12.08% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-scissor-two | 90,655 | 60,056 | +30,599 | +50.95% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-trocar | 72,015 | 58,745 | +13,270 | +22.59% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-ultrasound | 49,104 | 57,187 | -8,083 | -14.13% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-robotic-instrument-reach | 72,555 | 71,947 | +608 | +0.85% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-recording-provenance | 93,982 | 83,406 | +10,576 | +12.68% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-endoluminal-demo | 71,111 | 45,434 | +25,677 | +56.51% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-endoluminal-total-segmentator | 94,327 | 54,802 | +39,525 | +72.12% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-scissor-policy | 49,764 | 78,956 | -29,192 | -36.97% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-table-scissor-three | 70,785 | 75,016 | -4,231 | -5.64% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-ultrasound-probe-reach | 50,446 | 78,061 | -27,615 | -35.38% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,496,514 | 3,304,376 | -807,862 | -24.45% | skill 28/28; base 28/28 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 1 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 14 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`team-skills/holoscan/i4h-workflows/i4h-workflow-validate/SKILL.md`)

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
