# Skill Benchmark: ai4m-ar-sdk-troubleshoot

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-ar-sdk-troubleshoot`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 20 evaluation tasks (17 positive, 3 negative)
- Dataset digest: `sha256:2afc2411d6d002d1fc25dcf7c57a8375611a70397a068724c1aee79db1d79837` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_042648_2373_feb73c52e86a`
- Source digest: `sha256:59986799b16eadf8e1b49ddf249fa6af6a2c41b07304d467d9c18d4e7b91b183` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-ar-sdk-troubleshoot | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-troubleshoot | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-troubleshoot | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-troubleshoot | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-troubleshoot | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-ar-sdk-troubleshoot`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 94.4% — baseline ran, but no comparable score was available; uplift unavailable | 82.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 97.5% → 97.5% (±0.0 points) |
| Correctness | 66.0% → 97.0% (+31.0 points) | 62.0% → 88.0% (+26.0 points) |
| Discoverability | 96.8% — baseline ran, but no comparable score was available; uplift unavailable | 94.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 32.9% → 85.1% (+52.2 points) | 39.4% → 63.7% (+24.3 points) |
| Efficiency | 93.1% — baseline ran, but no comparable score was available; uplift unavailable | 70.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.7% → 93.6% (-3.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.9% → 84.8% (-3.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,485,799 | 1,613,990 | +871,809 | +54.02% | skill 20/20; base 20/20 |
| claude-code | ar-sdk-troubleshoot-arsdk-not-found-014 | 125,465 | 73,974 | +51,491 | +69.61% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-cmake-feature-skip-001 | 122,415 | 98,775 | +23,640 | +23.93% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-crash-stack-018 | 153,934 | 25,571 | +128,363 | +501.99% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-credentials-011 | 117,831 | 74,163 | +43,668 | +58.88% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-dll-not-found-002 | 162,239 | 73,761 | +88,478 | +119.95% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-docker-gpu-017 | 115,033 | 49,017 | +66,016 | +134.68% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-driver-gpu-016 | 119,359 | 49,663 | +69,696 | +140.34% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-empty-results-own-code-005 | 150,449 | 50,192 | +100,257 | +199.75% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-git-bash-127-013 | 119,489 | 50,140 | +69,349 | +138.31% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-moov-atom-004 | 146,449 | 48,951 | +97,498 | +199.17% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-negative-first-install-009 | 25,637 | 281,983 | -256,346 | -90.91% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-negative-run-media-010 | 100,291 | 99,510 | +781 | +0.78% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-negative-write-code-020 | 227,069 | 87,979 | +139,090 | +158.09% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-nvcv-load-error-003 | 85,992 | 74,320 | +11,672 | +15.71% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-slow-performance-007 | 151,821 | 98,723 | +53,098 | +53.78% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-status-name-015 | 154,298 | 50,800 | +103,498 | +203.74% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-system-change-019 | 87,634 | 50,309 | +37,325 | +74.19% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-triton-connect-006 | 115,749 | 74,761 | +40,988 | +54.83% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-unresolved-report-008 | 120,990 | 76,040 | +44,950 | +59.11% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-troubleshoot-vague-012 | 83,655 | 125,358 | -41,703 | -33.27% | skill 1/1; base 1/1 |
| codex | All cases | 2,178,018 | 911,440 | +1,266,578 | +138.96% | skill 20/20; base 20/20 |
| codex | ar-sdk-troubleshoot-arsdk-not-found-014 | 81,696 | 53,278 | +28,418 | +53.34% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-cmake-feature-skip-001 | 84,764 | 47,852 | +36,912 | +77.14% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-crash-stack-018 | 62,482 | 26,085 | +36,397 | +139.53% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-credentials-011 | 68,967 | 13,330 | +55,637 | +417.38% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-dll-not-found-002 | 73,285 | 45,100 | +28,185 | +62.49% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-docker-gpu-017 | 77,379 | 54,114 | +23,265 | +42.99% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-driver-gpu-016 | 74,462 | 35,803 | +38,659 | +107.98% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-empty-results-own-code-005 | 82,770 | 30,381 | +52,389 | +172.44% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-git-bash-127-013 | 78,966 | 59,760 | +19,206 | +32.14% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-moov-atom-004 | 79,618 | 49,916 | +29,702 | +59.50% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-negative-first-install-009 | 53,398 | 47,723 | +5,675 | +11.89% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-negative-run-media-010 | 79,128 | 57,784 | +21,344 | +36.94% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-negative-write-code-020 | 643,401 | 44,974 | +598,427 | +1330.61% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-nvcv-load-error-003 | 87,291 | 83,892 | +3,399 | +4.05% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-slow-performance-007 | 93,620 | 60,978 | +32,642 | +53.53% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-status-name-015 | 121,527 | 36,952 | +84,575 | +228.88% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-system-change-019 | 79,459 | 45,645 | +33,814 | +74.08% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-triton-connect-006 | 103,236 | 63,508 | +39,728 | +62.56% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-unresolved-report-008 | 88,032 | 13,612 | +74,420 | +546.72% | skill 1/1; base 1/1 |
| codex | ar-sdk-troubleshoot-vague-012 | 64,537 | 40,753 | +23,784 | +58.36% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,663,817 | 2,525,430 | +2,138,387 | +84.67% | skill 40/40; base 40/40 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 1 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 20 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **LOW** SCHEMA/author_format: Author must be of the form 'Name <email@host>' (`skills/ai4m-ar-sdk-troubleshoot/SKILL.md`)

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
