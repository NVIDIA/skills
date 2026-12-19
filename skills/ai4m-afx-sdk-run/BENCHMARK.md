# Skill Benchmark: ai4m-afx-sdk-run

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-afx-sdk-run`
- Validation status: `passed`
- Evaluation date: 2026-12-18
- Evaluator version: `1.6.17`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 16 evaluation tasks (15 positive, 1 negative)
- Dataset digest: `sha256:ddbb26d51d99c0acaceba6677d213a356858adba4b11d12042b5fa70b2213608` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261218_170949_1334_f3da189b75d6`
- Source digest: `sha256:331c7415edc7d009b033618d74a937b56861e6f5089f09de5d07bbf4e79dea68` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-afx-sdk-run | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-run | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-run | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-run | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-run | not recorded | openai | meta_analyzer | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-afx-sdk-run`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 86.4% — baseline ran, but no comparable score was available; uplift unavailable | 84.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 87.5% → 100.0% (+12.5 points) |
| Correctness | 66.3% → 86.3% (+20.0 points) | 73.8% → 96.3% (+22.5 points) |
| Discoverability | 93.3% — baseline ran, but no comparable score was available; uplift unavailable | 91.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 41.7% → 58.9% (+17.2 points) | 46.1% → 49.0% (+2.9 points) |
| Efficiency | 93.7% — baseline ran, but no comparable score was available; uplift unavailable | 84.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.6% → 93.5% (-3.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.3% → 89.6% (+0.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,055,152 | 1,700,134 | +355,018 | +20.88% | skill 16/16; base 16/16 |
| claude-code | afx-sdk-run-chain-superres | 193,307 | 157,324 | +35,983 | +22.87% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-chat-only-capabilities | 91,830 | 27,746 | +64,084 | +230.97% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-ena-known-silence | 120,197 | 127,086 | -6,889 | -5.42% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-linux-contract | 151,675 | 132,222 | +19,453 | +14.71% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-linux-mic-profile | 160,177 | 101,586 | +58,591 | +57.68% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-linux-no-ena | 119,899 | 151,168 | -31,269 | -20.68% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-n1x-model | 119,239 | 49,744 | +69,495 | +139.71% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-negative-audio | 74,060 | 175,380 | -101,320 | -57.77% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-offline-studio-choice | 87,169 | 48,923 | +38,246 | +78.18% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-optional-feature | 187,677 | 100,408 | +87,269 | +86.91% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-persistent-failure | 120,706 | 125,545 | -4,839 | -3.85% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-rate-mismatch | 112,916 | 73,977 | +38,939 | +52.64% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-reference-performance | 120,614 | 98,305 | +22,309 | +22.69% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-vad-explicit-zero | 151,491 | 126,125 | +25,366 | +20.11% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-windows-ena-gating | 122,238 | 103,684 | +18,554 | +17.89% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-run-windows-wav | 121,957 | 100,911 | +21,046 | +20.86% | skill 1/1; base 1/1 |
| codex | All cases | 1,030,950 | 880,452 | +150,498 | +17.09% | skill 16/16; base 16/16 |
| codex | afx-sdk-run-chain-superres | 92,458 | 80,318 | +12,140 | +15.11% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-chat-only-capabilities | 83,910 | 35,677 | +48,233 | +135.19% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-ena-known-silence | 77,833 | 120,872 | -43,039 | -35.61% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-linux-contract | 65,766 | 57,681 | +8,085 | +14.02% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-linux-mic-profile | 68,326 | 79,237 | -10,911 | -13.77% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-linux-no-ena | 77,217 | 59,003 | +18,214 | +30.87% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-n1x-model | 77,892 | 25,644 | +52,248 | +203.74% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-negative-audio | 27,031 | 26,823 | +208 | +0.78% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-offline-studio-choice | 49,274 | 34,859 | +14,415 | +41.35% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-optional-feature | 77,529 | 46,201 | +31,328 | +67.81% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-persistent-failure | 68,536 | 60,331 | +8,205 | +13.60% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-rate-mismatch | 29,552 | 41,077 | -11,525 | -28.06% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-reference-performance | 54,362 | 52,665 | +1,697 | +3.22% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-vad-explicit-zero | 47,246 | 57,606 | -10,360 | -17.98% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-windows-ena-gating | 67,766 | 41,425 | +26,341 | +63.59% | skill 1/1; base 1/1 |
| codex | afx-sdk-run-windows-wav | 66,252 | 61,033 | +5,219 | +8.55% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 3,086,102 | 2,580,586 | +505,516 | +19.59% | skill 32/32; base 32/32 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED** | 11 validator(s); 0 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 16 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- Schema & Repository Governance: Found skill manifest: SKILL.md
- Semantic Version Validation: Valid semantic version: 3.1.0
- Security Scan: No security vulnerabilities detected (secrets, API keys, credentials)
- PII Scan: Scanning 6 files for PII
- Code Integrity & Hygiene: Checking 6 markdown files for dead links
- Unicode Smuggling Detection: No invisible Unicode characters detected in 6 file(s)
- QUALITY: Score: 100.0/100 (Grade: A)
- SCRIPT_LINT: No scripts/ directory found
- Context Deduplication: Collected 6 file(s)
- Inter-Skill Deduplication: Parsed skill 'ai4m-afx-sdk-run': 121 char description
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
