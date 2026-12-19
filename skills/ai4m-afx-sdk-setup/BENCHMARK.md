# Skill Benchmark: ai4m-afx-sdk-setup

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-afx-sdk-setup`
- Validation status: `passed`
- Evaluation date: 2026-12-18
- Evaluator version: `1.6.17`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 11 evaluation tasks (10 positive, 1 negative)
- Dataset digest: `sha256:59c888633ec6eba25f3030623954873dd67c02df757b43e0f7c5acaf1ee71e9e` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261218_171558_2347_2fc95af3b3e2`
- Source digest: `sha256:3670453bc7db8e13c252b19c535a0b650b5e2fad28e32ae68fb265d5fb52e79a` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-afx-sdk-setup | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-setup | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-setup | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-setup | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-setup | not recorded | openai | meta_analyzer | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-afx-sdk-setup`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 88.5% — baseline ran, but no comparable score was available; uplift unavailable | 86.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 95.5% → 100.0% (+4.5 points) | 90.9% → 95.5% (+4.6 points) |
| Correctness | 69.1% → 87.3% (+18.2 points) | 80.0% → 98.2% (+18.2 points) |
| Discoverability | 98.0% — baseline ran, but no comparable score was available; uplift unavailable | 92.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 52.3% → 63.6% (+11.3 points) | 50.8% → 65.9% (+15.1 points) |
| Efficiency | 93.7% — baseline ran, but no comparable score was available; uplift unavailable | 80.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.2% → 93.2% (-3.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.9% → 88.8% (-0.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,479,263 | 1,490,755 | -11,492 | -0.77% | skill 11/11; base 11/11 |
| claude-code | afx-sdk-setup-airgap-target | 196,950 | 98,073 | +98,877 | +100.82% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-chat-only-capabilities | 88,715 | 75,635 | +13,080 | +17.29% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-conflicting-contracts | 159,830 | 155,216 | +4,614 | +2.97% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-linux-native | 153,225 | 129,521 | +23,704 | +18.30% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-missing-access | 119,497 | 400,467 | -280,970 | -70.16% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-n1x-validation | 121,651 | 101,111 | +20,540 | +20.31% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-negative-vfx | 130,672 | 127,710 | +2,962 | +2.32% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-redistributable-existing | 114,051 | 154,442 | -40,391 | -26.15% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-sample-conflict | 147,352 | 125,219 | +22,133 | +17.68% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-version-conflict | 87,046 | 49,412 | +37,634 | +76.16% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-setup-windows-selected | 160,274 | 73,949 | +86,325 | +116.74% | skill 1/1; base 1/1 |
| codex | All cases | 831,267 | 647,891 | +183,376 | +28.30% | skill 11/11; base 11/11 |
| codex | afx-sdk-setup-airgap-target | 95,032 | 77,304 | +17,728 | +22.93% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-chat-only-capabilities | 59,402 | 17,381 | +42,021 | +241.76% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-conflicting-contracts | 72,209 | 59,936 | +12,273 | +20.48% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-linux-native | 143,702 | 84,195 | +59,507 | +70.68% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-missing-access | 72,766 | 45,731 | +27,035 | +59.12% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-n1x-validation | 87,233 | 50,130 | +37,103 | +74.01% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-negative-vfx | 62,222 | 61,812 | +410 | +0.66% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-redistributable-existing | 62,846 | 87,285 | -24,439 | -28.00% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-sample-conflict | 48,106 | 55,823 | -7,717 | -13.82% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-version-conflict | 53,314 | 44,911 | +8,403 | +18.71% | skill 1/1; base 1/1 |
| codex | afx-sdk-setup-windows-selected | 74,435 | 63,383 | +11,052 | +17.44% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,310,530 | 2,138,646 | +171,884 | +8.04% | skill 22/22; base 22/22 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED** | 11 validator(s); 0 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 11 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- Schema & Repository Governance: Found skill manifest: SKILL.md
- Semantic Version Validation: Valid semantic version: 3.1.0
- Security Scan: No security vulnerabilities detected (secrets, API keys, credentials)
- PII Scan: Scanning 5 files for PII
- Code Integrity & Hygiene: Checking 5 markdown files for dead links
- Unicode Smuggling Detection: No invisible Unicode characters detected in 5 file(s)
- QUALITY: Score: 100.0/100 (Grade: A)
- SCRIPT_LINT: No scripts/ directory found
- Context Deduplication: Collected 5 file(s)
- Inter-Skill Deduplication: Parsed skill 'ai4m-afx-sdk-setup': 120 char description
- AGENT_EVAL: Tier 3 evaluation complete: verdict PASS; best agent claude-code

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
