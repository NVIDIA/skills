# Skill Benchmark: ai4m-afx-sdk-dev

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-afx-sdk-dev`
- Validation status: `passed`
- Evaluation date: 2026-12-18
- Evaluator version: `1.6.17`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 17 evaluation tasks (16 positive, 1 negative)
- Dataset digest: `sha256:82f642bffd6ddc8eaec27b942139b2e7417d0b604a176ff883328607c66ec322` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261218_165626_329_fdbe1c7c4dd3`
- Source digest: `sha256:1cc9836417d2c14a292a574ac638a542b4f957f3481063eb035ddf86144640f3` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-afx-sdk-dev | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-dev | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-dev | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-dev | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-afx-sdk-dev | not recorded | openai | meta_analyzer | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-afx-sdk-dev`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 88.5% — baseline ran, but no comparable score was available; uplift unavailable | 83.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 94.1% → 94.1% (±0.0 points) |
| Correctness | 68.2% → 90.6% (+22.4 points) | 80.0% → 92.9% (+12.9 points) |
| Discoverability | 97.8% — baseline ran, but no comparable score was available; uplift unavailable | 90.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 39.0% → 59.6% (+20.6 points) | 41.7% → 53.7% (+12.0 points) |
| Efficiency | 94.4% — baseline ran, but no comparable score was available; uplift unavailable | 85.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 95.0% → 92.2% (-2.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.4% → 89.4% (-2.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,609,338 | 2,300,475 | +308,863 | +13.43% | skill 17/17; base 17/17 |
| claude-code | afx-sdk-dev-chat-only-capabilities | 188,416 | 98,672 | +89,744 | +90.95% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-custom-wav-io | 226,578 | 125,319 | +101,259 | +80.80% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-destroy-error-ownership | 93,930 | 75,491 | +18,439 | +24.43% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-ena-diagnostics | 127,009 | 153,506 | -26,497 | -17.26% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-gpu-context-policy | 89,335 | 50,887 | +38,448 | +75.56% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-linux-batch-count | 195,929 | 73,822 | +122,107 | +165.41% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-linux-reset | 241,041 | 734,903 | -493,862 | -67.20% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-logger-target | 88,617 | 99,772 | -11,155 | -11.18% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-missing-runtime | 121,343 | 74,115 | +47,228 | +63.72% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-n1x-build | 165,155 | 101,772 | +63,383 | +62.28% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-negative-python | 151,358 | 138,868 | +12,490 | +8.99% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-reset-forbidden-recreate-documented | 159,485 | 99,124 | +60,361 | +60.89% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-reset-unsupported | 263,348 | 125,961 | +137,387 | +109.07% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-review-only-no-build | 122,226 | 123,688 | -1,462 | -1.18% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-superres-buffers | 161,689 | 75,641 | +86,048 | +113.76% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-two-call-sizing | 89,186 | 25,032 | +64,154 | +256.29% | skill 1/1; base 1/1 |
| claude-code | afx-sdk-dev-unsupported-chain | 124,693 | 123,902 | +791 | +0.64% | skill 1/1; base 1/1 |
| codex | All cases | 1,471,946 | 893,630 | +578,316 | +64.72% | skill 17/17; base 17/17 |
| codex | afx-sdk-dev-chat-only-capabilities | 48,823 | 40,960 | +7,863 | +19.20% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-custom-wav-io | 89,680 | 75,343 | +14,337 | +19.03% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-destroy-error-ownership | 53,160 | 41,090 | +12,070 | +29.37% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-ena-diagnostics | 113,013 | 54,678 | +58,335 | +106.69% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-gpu-context-policy | 74,129 | 35,578 | +38,551 | +108.36% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-linux-batch-count | 73,897 | 53,601 | +20,296 | +37.86% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-linux-reset | 117,633 | 45,349 | +72,284 | +159.39% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-logger-target | 50,946 | 54,157 | -3,211 | -5.93% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-missing-runtime | 67,505 | 41,713 | +25,792 | +61.83% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-n1x-build | 94,179 | 35,223 | +58,956 | +167.38% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-negative-python | 200,439 | 149,463 | +50,976 | +34.11% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-reset-forbidden-recreate-documented | 107,184 | 56,826 | +50,358 | +88.62% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-reset-unsupported | 140,121 | 45,218 | +94,903 | +209.88% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-review-only-no-build | 68,237 | 40,304 | +27,933 | +69.31% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-superres-buffers | 52,789 | 57,575 | -4,786 | -8.31% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-two-call-sizing | 71,165 | 21,563 | +49,602 | +230.03% | skill 1/1; base 1/1 |
| codex | afx-sdk-dev-unsupported-chain | 49,046 | 44,989 | +4,057 | +9.02% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,081,284 | 3,194,105 | +887,179 | +27.78% | skill 34/34; base 34/34 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED** | 11 validator(s); 0 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 17 task(s) |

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
- Inter-Skill Deduplication: Parsed skill 'ai4m-afx-sdk-dev': 127 char description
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
