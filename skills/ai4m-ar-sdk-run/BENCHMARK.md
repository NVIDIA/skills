# Skill Benchmark: ai4m-ar-sdk-run

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-ar-sdk-run`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 18 evaluation tasks (12 positive, 6 negative)
- Dataset digest: `sha256:e12931a9caff023bd79a693d6dd9d28ef9a48b72fb73e9013003591c848605f2` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_040757_273_5e274d573791`
- Source digest: `sha256:a088fcb0d3f2b2181fd72429b73e5264b18510eb4ebaf20641d68456fb02a82a` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-ar-sdk-run | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-run | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-run | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-run | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-run | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-ar-sdk-run`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 94.6% — baseline ran, but no comparable score was available; uplift unavailable | 88.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 86.1% → 100.0% (+13.9 points) | 83.3% → 94.4% (+11.1 points) |
| Correctness | 74.4% → 100.0% (+25.6 points) | 66.7% → 92.2% (+25.5 points) |
| Discoverability | 97.5% — baseline ran, but no comparable score was available; uplift unavailable | 86.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 62.0% → 94.4% (+32.4 points) | 63.6% → 83.7% (+20.1 points) |
| Efficiency | 81.3% — baseline ran, but no comparable score was available; uplift unavailable | 87.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.8% → 93.7% (-1.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.5% → 89.1% (+2.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,582,481 | 1,944,764 | +637,717 | +32.79% | skill 18/18; base 18/18 |
| claude-code | ar-sdk-run-contextual-choose-app-008 | 152,414 | 98,051 | +54,363 | +55.44% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-contextual-credentials-010 | 119,825 | 75,390 | +44,435 | +58.94% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-contextual-docker-015 | 163,261 | 99,073 | +64,188 | +64.79% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-contextual-plan-help-007 | 95,406 | 25,533 | +69,873 | +273.66% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-contextual-triton-009 | 128,247 | 152,009 | -23,762 | -15.63% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-explicit-demo-002 | 149,384 | 125,965 | +23,419 | +18.59% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-explicit-landmarks-001 | 119,607 | 100,138 | +19,469 | +19.44% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-implicit-image-004 | 129,699 | 99,837 | +29,862 | +29.91% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-implicit-lipsync-audio-003 | 150,459 | 154,270 | -3,811 | -2.47% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-implicit-overwrite-006 | 151,686 | 100,408 | +51,278 | +51.07% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-implicit-waiver-016 | 186,261 | 101,235 | +85,026 | +83.99% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-implicit-webcam-005 | 150,586 | 74,840 | +75,746 | +101.21% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-negative-audio-017 | 131,935 | 129,590 | +2,345 | +1.81% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-negative-dev-011 | 321,879 | 100,379 | +221,500 | +220.66% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-negative-ffmpeg-012 | 202,685 | 175,336 | +27,349 | +15.60% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-negative-install-014 | 25,316 | 184,617 | -159,301 | -86.29% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-negative-opencv-018 | 74,970 | 74,397 | +573 | +0.77% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-run-negative-troubleshoot-013 | 128,861 | 73,696 | +55,165 | +74.85% | skill 1/1; base 1/1 |
| codex | All cases | 1,843,988 | 2,928,264 | -1,084,276 | -37.03% | skill 18/18; base 18/18 |
| codex | ar-sdk-run-contextual-choose-app-008 | 77,488 | 60,559 | +16,929 | +27.95% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-contextual-credentials-010 | 68,841 | 81,334 | -12,493 | -15.36% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-contextual-docker-015 | 94,175 | 58,615 | +35,560 | +60.67% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-contextual-plan-help-007 | 14,512 | 14,121 | +391 | +2.77% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-contextual-triton-009 | 70,710 | 222,163 | -151,453 | -68.17% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-explicit-demo-002 | 73,385 | 63,549 | +9,836 | +15.48% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-explicit-landmarks-001 | 92,757 | 643,694 | -550,937 | -85.59% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-implicit-image-004 | 68,541 | 62,059 | +6,482 | +10.44% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-implicit-lipsync-audio-003 | 72,934 | 165,930 | -92,996 | -56.05% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-implicit-overwrite-006 | 93,083 | 151,829 | -58,746 | -38.69% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-implicit-waiver-016 | 71,108 | 79,415 | -8,307 | -10.46% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-implicit-webcam-005 | 29,732 | 46,698 | -16,966 | -36.33% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-negative-audio-017 | 87,011 | 118,872 | -31,861 | -26.80% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-negative-dev-011 | 631,772 | 874,246 | -242,474 | -27.74% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-negative-ffmpeg-012 | 130,503 | 84,059 | +46,444 | +55.25% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-negative-install-014 | 33,768 | 36,885 | -3,117 | -8.45% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-negative-opencv-018 | 81,141 | 97,824 | -16,683 | -17.05% | skill 1/1; base 1/1 |
| codex | ar-sdk-run-negative-troubleshoot-013 | 52,527 | 66,412 | -13,885 | -20.91% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,426,469 | 4,873,028 | -446,559 | -9.16% | skill 36/36; base 36/36 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 2 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 18 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/Unbounded Output (OH3): Output Handling: no trimming (`references/chaining.md:29`)
- **LOW** SCHEMA/author_format: Author must be of the form 'Name <email@host>' (`skills/ai4m-ar-sdk-run/SKILL.md`)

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
