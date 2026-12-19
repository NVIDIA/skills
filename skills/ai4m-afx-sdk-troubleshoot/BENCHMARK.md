# Skill Benchmark: ai4m-afx-sdk-troubleshoot

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-afx-sdk-troubleshoot`
- Validation status: `passed`
- Evaluation date: 2026-12-18
- Evaluator version: `1.6.17`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 11 evaluation tasks (10 positive, 1 negative)
- Dataset digest: `sha256:bdec8631df99c115f24c5615e4d73755b110c6d69eb8711b1548ce75e5b4293e` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261218_172109_3073_813e28f167a3`
- Source digest: `sha256:86a9d5f507d7ceda754109b14ff8f0ad696ad0916695918a1ecd97f9b2405006` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-afx-sdk-troubleshoot | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-troubleshoot | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-troubleshoot | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-troubleshoot | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-troubleshoot | not recorded | openai | meta_analyzer | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-afx-sdk-troubleshoot`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | Not available | 84.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | Not available | 100.0% → 100.0% (±0.0 points) |
| Correctness | Not available | 87.3% → 92.7% (+5.4 points) |
| Discoverability | Not available | 93.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | Not available | 56.1% → 60.6% (+4.5 points) |
| Efficiency | Not available | 75.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.6% → 89.3% (-1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 738,940 | 498,810 | +240,130 | +48.14% | skill 11/11; base 11/11 |
| claude-code | afx-sdk-troubleshoot-arm64-cache | 0 | 0 | +0 | N/A | skill 1/1; base 1/1; Baseline total tokens are zero; percentage change is undefined. |
| claude-code | afx-sdk-troubleshoot-chat-only-capabilities | 0 | 0 | +0 | N/A | skill 1/1; base 1/1; Baseline total tokens are zero; percentage change is undefined. |
| claude-code | afx-sdk-troubleshoot-empty-output | 0 | 24,596 | -24,596 | -100.00% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-troubleshoot-extraction-discovery | 0 | 0 | +0 | N/A | skill 1/1; base 1/1; Baseline total tokens are zero; percentage change is undefined. |
| claude-code | afx-sdk-troubleshoot-linux-library | 153,297 | 74,178 | +79,119 | +106.66% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-troubleshoot-linux-open-files | 156,732 | 99,976 | +56,756 | +56.77% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-troubleshoot-model-version | 24,137 | 100,219 | -76,082 | -75.92% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-troubleshoot-n1x-load | 125,621 | 0 | +125,621 | N/A | skill 1/1; base 1/1; Baseline total tokens are zero; percentage change is undefined. |
| claude-code | afx-sdk-troubleshoot-negative-general | 24,861 | 49,330 | -24,469 | -49.60% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-troubleshoot-wav-rate | 89,644 | 100,596 | -10,952 | -10.89% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-troubleshoot-windows-loader | 164,648 | 49,915 | +114,733 | +229.86% | skill 1/1; base 1/1 |
| codex | All cases | 613,953 | 432,847 | +181,106 | +41.84% | skill 11/11; base 11/11 |
| codex | afx-sdk-troubleshoot-arm64-cache | 72,103 | 54,920 | +17,183 | +31.29% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-chat-only-capabilities | 33,895 | 13,608 | +20,287 | +149.08% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-empty-output | 51,453 | 17,751 | +33,702 | +189.86% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-extraction-discovery | 56,922 | 53,332 | +3,590 | +6.73% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-linux-library | 52,491 | 57,385 | -4,894 | -8.53% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-linux-open-files | 73,603 | 58,072 | +15,531 | +26.74% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-model-version | 76,548 | 41,318 | +35,230 | +85.27% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-n1x-load | 52,462 | 25,709 | +26,753 | +104.06% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-negative-general | 13,465 | 17,666 | -4,201 | -23.78% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-wav-rate | 52,193 | 49,383 | +2,810 | +5.69% | skill 1/1; base 1/1 |
| codex | afx-sdk-troubleshoot-windows-loader | 78,818 | 43,703 | +35,115 | +80.35% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,352,893 | 931,657 | +421,236 | +45.21% | skill 22/22; base 22/22 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 2 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 11 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/The chat-only manifest is contradicted by instructions to directly modify and restore local files. (SDI-1): Excessive Agency: The chat-only manifest is contradicted by instructions to directly modify and restore local files. (`SKILL.md:165`)
- **MEDIUM** SECURITY/The checklist directs agent-run smoke tests despite the manifest's chat-only, user-run workflow. (SDI-1): Excessive Agency: The checklist directs agent-run smoke tests despite the manifest's chat-only, user-run workflow. (`references/release-evidence-checklist.md:23`)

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
