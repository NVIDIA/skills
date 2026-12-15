# Skill Benchmark: i4h-workflow-validate

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `i4h-workflow-validate`
- Validation status: `passed`
- Evaluation date: 2026-12-15
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 17 evaluation tasks (17 positive)
- Dataset digest: `sha256:4d27d3960e860e8bd9e4e5e58c4d0ec2a45587d9e5980555ffdf7d9981541fb7` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261215_014907_288_5ba4fc333472`
- Source digest: `sha256:3b9f3d8942966426c5788ffb50b98fc317c755e37bc18809330a97a7226a64e4` (skill-evaluator-source-tree/2)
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
| Overall | 95.1% — baseline ran, but no comparable score was available; uplift unavailable | 94.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 52.9% → 98.8% (+45.9 points) | 78.8% → 98.8% (+20.0 points) |
| Discoverability | 96.2% — baseline ran, but no comparable score was available; uplift unavailable | 94.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 27.5% → 83.9% (+56.4 points) | 56.4% → 82.6% (+26.2 points) |
| Efficiency | 96.8% — baseline ran, but no comparable score was available; uplift unavailable | 95.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.8% → 93.6% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 85.0% → 90.2% (+5.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,860,970 | 2,512,176 | -651,206 | -25.92% | skill 17/17; base 17/17 |
| claude-code | i4h-workflow-validate-readme-new-env-rule-based-record | 119,545 | 130,436 | -10,891 | -8.35% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-locomanip-cart | 119,330 | 75,305 | +44,025 | +58.46% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-locomanip-tray | 119,612 | 74,378 | +45,234 | +60.82% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-new-checkpoint | 89,625 | 134,691 | -45,066 | -33.46% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-scissor-two | 118,719 | 253,881 | -135,162 | -53.24% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-surgical-poke-chole-rule-based | 119,666 | 76,075 | +43,591 | +57.30% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-surgical-poke-newton | 106,092 | 74,188 | +31,904 | +43.00% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-surgical-poke-rule-based | 108,225 | 278,495 | -170,270 | -61.14% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-trocar | 121,111 | 76,221 | +44,890 | +58.89% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-quick-ultrasound | 120,145 | 230,161 | -110,016 | -47.80% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-readme-robotic-instrument-reach | 57,990 | 102,059 | -44,069 | -43.18% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-recording-provenance | 113,876 | 243,609 | -129,733 | -53.25% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-endoluminal-demo | 108,863 | 218,735 | -109,872 | -50.23% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-endoluminal-total-segmentator | 109,861 | 76,147 | +33,714 | +44.27% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-specialty-scissor-policy | 151,816 | 75,508 | +76,308 | +101.06% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-table-scissor-three | 118,849 | 315,597 | -196,748 | -62.34% | skill 1/1; base 1/1 |
| claude-code | i4h-workflow-validate-ultrasound-probe-reach | 57,645 | 76,690 | -19,045 | -24.83% | skill 1/1; base 1/1 |
| codex | All cases | 1,230,611 | 1,093,360 | +137,251 | +12.55% | skill 17/17; base 17/17 |
| codex | i4h-workflow-validate-readme-new-env-rule-based-record | 49,253 | 63,325 | -14,072 | -22.22% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-locomanip-cart | 71,311 | 56,064 | +15,247 | +27.20% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-locomanip-tray | 91,278 | 69,916 | +21,362 | +30.55% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-new-checkpoint | 50,586 | 75,331 | -24,745 | -32.85% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-scissor-two | 70,974 | 57,304 | +13,670 | +23.86% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-surgical-poke-chole-rule-based | 70,660 | 50,394 | +20,266 | +40.22% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-surgical-poke-newton | 90,912 | 35,634 | +55,278 | +155.13% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-surgical-poke-rule-based | 91,063 | 49,424 | +41,639 | +84.25% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-trocar | 49,972 | 73,032 | -23,060 | -31.58% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-quick-ultrasound | 49,385 | 46,722 | +2,663 | +5.70% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-readme-robotic-instrument-reach | 72,492 | 76,305 | -3,813 | -5.00% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-recording-provenance | 114,521 | 106,650 | +7,871 | +7.38% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-endoluminal-demo | 71,364 | 56,992 | +14,372 | +25.22% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-endoluminal-total-segmentator | 115,981 | 62,004 | +53,977 | +87.05% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-specialty-scissor-policy | 49,291 | 62,693 | -13,402 | -21.38% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-table-scissor-three | 48,956 | 62,487 | -13,531 | -21.65% | skill 1/1; base 1/1 |
| codex | i4h-workflow-validate-ultrasound-probe-reach | 72,612 | 89,083 | -16,471 | -18.49% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 3,091,581 | 3,605,536 | -513,955 | -14.25% | skill 34/34; base 34/34 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 1 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 17 task(s) |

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
