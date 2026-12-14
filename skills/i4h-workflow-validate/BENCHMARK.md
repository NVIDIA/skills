# Skill Benchmark: i4h-workflow-validate

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `i4h-workflow-validate`
- Validation status: `passed`
- Evaluation date: 2026-12-13
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 21 evaluation tasks (21 positive)
- Dataset digest: `sha256:8f151f62365132a251d026594817ce0e24726116b754e7e6e8835e553deed041` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261213_104610_295_4e6f87ff85f8`
- Source digest: `sha256:5c08cbe281c95cbe2e72773a8981a3ea21d1e3562b1c895814f651bbf0754263` (skill-evaluator-source-tree/2)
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
| Overall | 95.9% — baseline ran, but no comparable score was available; uplift unavailable | 94.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 95.2% → 100.0% (+4.8 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 57.1% → 100.0% (+42.9 points) | 80.0% → 99.1% (+19.1 points) |
| Discoverability | 95.6% — baseline ran, but no comparable score was available; uplift unavailable | 94.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 30.7% → 87.0% (+56.3 points) | 56.6% → 83.9% (+27.3 points) |
| Efficiency | 96.8% — baseline ran, but no comparable score was available; uplift unavailable | 95.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.1% → 93.6% (-0.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 85.6% → 90.5% (+4.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,354,255 | 3,532,854 | -1,178,599 | -33.36% | skill 21/21; base 21/21 |
| claude-code | i4h-workflow-validate-readme-new-env-rule-based-record | 89,027 | 102,170 | -13,143 | -12.86% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-locomanip-cart | 185,127 | 76,204 | +108,923 | +142.94% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-locomanip-tray | 119,715 | 74,483 | +45,232 | +60.73% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-new-checkpoint | 90,192 | 167,318 | -77,126 | -46.10% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-scissor-two | 119,456 | 386,312 | -266,856 | -69.08% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-surgical-lift-needle-rule-based | 88,941 | 74,219 | +14,722 | +19.84% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-surgical-reach-newton | 119,216 | 158,116 | -38,900 | -24.60% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-surgical-reach-rule-based | 120,045 | 74,695 | +45,350 | +60.71% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-trocar | 120,675 | 74,999 | +45,676 | +60.90% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-ultrasound | 119,783 | 186,865 | -67,082 | -35.90% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-robotic-instrument-reach | 58,371 | 254,860 | -196,489 | -77.10% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-recording-provenance | 84,346 | 376,116 | -291,770 | -77.57% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-endoluminal-demo | 120,139 | 329,217 | -209,078 | -63.51% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-endoluminal-total-segmentator | 113,737 | 76,988 | +36,749 | +47.73% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-scissor-policy | 120,318 | 99,367 | +20,951 | +21.08% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-surgical-dual-psm | 118,726 | 99,035 | +19,691 | +19.88% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-surgical-lift-block | 150,991 | 99,298 | +51,693 | +52.06% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-surgical-lift-needle-organs | 119,417 | 74,133 | +45,284 | +61.08% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-surgical-star | 119,056 | 102,575 | +16,481 | +16.07% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-table-scissor-three | 119,092 | 304,168 | -185,076 | -60.85% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-ultrasound-probe-reach | 57,885 | 341,716 | -283,831 | -83.06% | skill 1/1; base 1/1 |
| codex | All cases | 1,325,000 | 1,297,799 | +27,201 | +2.10% | skill 21/21; base 21/21 |
| codex | i4h-workflow-validate-readme-new-env-rule-based-record | 49,092 | 45,354 | +3,738 | +8.24% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-locomanip-cart | 49,724 | 83,675 | -33,951 | -40.57% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-locomanip-tray | 49,986 | 77,032 | -27,046 | -35.11% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-new-checkpoint | 95,187 | 101,973 | -6,786 | -6.65% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-scissor-two | 49,551 | 43,719 | +5,832 | +13.34% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-surgical-lift-needle-rule-based | 48,908 | 46,388 | +2,520 | +5.43% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-surgical-reach-newton | 71,363 | 43,086 | +28,277 | +65.63% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-surgical-reach-rule-based | 49,296 | 41,175 | +8,121 | +19.72% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-trocar | 72,310 | 83,009 | -10,699 | -12.89% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-ultrasound | 71,266 | 57,295 | +13,971 | +24.38% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-robotic-instrument-reach | 73,015 | 53,741 | +19,274 | +35.86% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-recording-provenance | 93,747 | 89,792 | +3,955 | +4.40% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-endoluminal-demo | 91,160 | 50,596 | +40,564 | +80.17% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-endoluminal-total-segmentator | 94,548 | 61,102 | +33,446 | +54.74% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-scissor-policy | 49,609 | 61,283 | -11,674 | -19.05% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-surgical-dual-psm | 48,204 | 36,000 | +12,204 | +33.90% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-surgical-lift-block | 48,980 | 58,491 | -9,511 | -16.26% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-surgical-lift-needle-organs | 48,747 | 49,994 | -1,247 | -2.49% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-surgical-star | 48,687 | 55,255 | -6,568 | -11.89% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-table-scissor-three | 49,003 | 74,682 | -25,679 | -34.38% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-ultrasound-probe-reach | 72,617 | 84,157 | -11,540 | -13.71% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 3,679,255 | 4,830,653 | -1,151,398 | -23.84% | skill 42/42; base 42/42 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 1 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 21 task(s) |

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
