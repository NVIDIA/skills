# Skill Benchmark: ai4m-ar-sdk-setup

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-ar-sdk-setup`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 19 evaluation tasks (14 positive, 5 negative)
- Dataset digest: `sha256:2a03de3140f99797d2d3ef98e11306b8f852dc21bf0155011ec441f18ea42644` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_041742_1307_78356900602c`
- Source digest: `sha256:c551165752ca2209682a2de9548a8235a4f07f0440369a2affffc28d9406cd0c` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-ar-sdk-setup | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-setup | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-setup | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-setup | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-ar-sdk-setup | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-ar-sdk-setup`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 89.2% — baseline ran, but no comparable score was available; uplift unavailable | 84.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 94.7% → 100.0% (+5.3 points) | 89.5% → 97.4% (+7.9 points) |
| Correctness | 67.4% → 92.6% (+25.2 points) | 67.4% → 89.5% (+22.1 points) |
| Discoverability | 96.1% — baseline ran, but no comparable score was available; uplift unavailable | 93.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 58.7% → 82.6% (+23.9 points) | 61.2% → 77.2% (+16.0 points) |
| Efficiency | 74.8% — baseline ran, but no comparable score was available; uplift unavailable | 65.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 92.8% → 91.2% (-1.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.5% → 85.5% (+1.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 4,211,063 | 3,242,808 | +968,255 | +29.86% | skill 19/19; base 19/19 |
| claude-code | ar-sdk-setup-contextual-docker-014 | 192,228 | 99,772 | +92,456 | +92.67% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-contextual-installer-result-016 | 225,082 | 74,972 | +150,110 | +200.22% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-contextual-linux-vs-windows-015 | 88,293 | 152,796 | -64,503 | -42.22% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-contextual-offered-key-011 | 87,000 | 24,526 | +62,474 | +254.73% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-contextual-restricted-feature-017 | 309,349 | 517,837 | -208,488 | -40.26% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-contextual-system-wide-012 | 152,936 | 127,414 | +25,522 | +20.03% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-contextual-validate-003 | 195,836 | 75,809 | +120,027 | +158.33% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-explicit-install-001 | 417,593 | 512,323 | -94,730 | -18.49% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-general-setup-019 | 641,383 | 129,680 | +511,703 | +394.59% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-implicit-samples-002 | 230,472 | 76,015 | +154,457 | +203.19% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-missing-key-005 | 221,397 | 314,786 | -93,389 | -29.67% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-multi-gpu-018 | 441,999 | 154,466 | +287,533 | +186.15% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-negative-code-009 | 185,538 | 143,394 | +42,144 | +29.39% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-negative-cuda-006 | 25,222 | 24,937 | +285 | +1.14% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-negative-error-008 | 102,278 | 74,347 | +27,931 | +37.57% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-negative-run-007 | 102,276 | 74,190 | +28,086 | +37.86% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-negative-version-mismatch-013 | 233,177 | 99,139 | +134,038 | +135.20% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-triton-client-004 | 236,952 | 319,676 | -82,724 | -25.88% | skill 1/1; base 1/1 |
| claude-code | ar-sdk-setup-waiver-no-key-010 | 122,052 | 246,729 | -124,677 | -50.53% | skill 1/1; base 1/1 |
| codex | All cases | 1,445,245 | 1,447,150 | -1,905 | -0.13% | skill 19/19; base 19/19 |
| codex | ar-sdk-setup-contextual-docker-014 | 76,723 | 55,974 | +20,749 | +37.07% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-contextual-installer-result-016 | 93,240 | 63,468 | +29,772 | +46.91% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-contextual-linux-vs-windows-015 | 77,716 | 33,624 | +44,092 | +131.13% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-contextual-offered-key-011 | 34,071 | 17,624 | +16,447 | +93.32% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-contextual-restricted-feature-017 | 76,532 | 39,055 | +37,477 | +95.96% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-contextual-system-wide-012 | 202,341 | 55,936 | +146,405 | +261.74% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-contextual-validate-003 | 66,344 | 35,390 | +30,954 | +87.47% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-explicit-install-001 | 29,782 | 59,242 | -29,460 | -49.73% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-general-setup-019 | 75,284 | 42,610 | +32,674 | +76.68% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-implicit-samples-002 | 67,126 | 89,854 | -22,728 | -25.29% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-missing-key-005 | 79,347 | 59,221 | +20,126 | +33.98% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-multi-gpu-018 | 158,043 | 305,477 | -147,434 | -48.26% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-negative-code-009 | 58,618 | 36,411 | +22,207 | +60.99% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-negative-cuda-006 | 22,018 | 17,717 | +4,301 | +24.28% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-negative-error-008 | 17,610 | 21,672 | -4,062 | -18.74% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-negative-run-007 | 58,012 | 56,636 | +1,376 | +2.43% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-negative-version-mismatch-013 | 45,750 | 44,465 | +1,285 | +2.89% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-triton-client-004 | 70,832 | 319,184 | -248,352 | -77.81% | skill 1/1; base 1/1 |
| codex | ar-sdk-setup-waiver-no-key-010 | 135,856 | 93,590 | +42,266 | +45.16% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,656,308 | 4,689,958 | +966,350 | +20.60% | skill 38/38; base 38/38 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 5 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 19 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_efficiency: Large skill (5039 tokens, recommended max <5000). Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy (`skills/ai4m-ar-sdk-setup/SKILL.md`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without approval (`SKILL.md:170`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: run as root (`SKILL.md:212`)
- **LOW** QUALITY/quality_reliability: Structured output is used but no dedicated Output Format section is documented (`skills/ai4m-ar-sdk-setup/SKILL.md`)
- **LOW** SCHEMA/author_format: Author must be of the form 'Name <email@host>' (`skills/ai4m-ar-sdk-setup/SKILL.md`)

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
