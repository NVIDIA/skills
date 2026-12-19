# Skill Benchmark: ai4m-vfx-sdk-setup

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-vfx-sdk-setup`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (8 positive, 4 negative)
- Dataset digest: `sha256:3343232eedea49ae6b387ac17027c0eff385fed70e716a96484db923bbc06441` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_044754_4546_a04d560dc143`
- Source digest: `sha256:0a94e66dae61f701bd7da78fde39cadd45d3940fb0ac577880a54140f4e2dd83` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-vfx-sdk-setup | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-setup | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-setup | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-setup | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-setup | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-vfx-sdk-setup`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 87.8% — baseline ran, but no comparable score was available; uplift unavailable | 81.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 95.8% → 91.7% (-4.1 points) | 91.7% → 87.5% (-4.2 points) |
| Correctness | 68.3% → 98.3% (+30.0 points) | 70.0% → 91.7% (+21.7 points) |
| Discoverability | 96.0% — baseline ran, but no comparable score was available; uplift unavailable | 88.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 52.4% → 86.5% (+34.1 points) | 59.3% → 72.6% (+13.3 points) |
| Efficiency | 66.3% — baseline ran, but no comparable score was available; uplift unavailable | 66.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.3% → 92.1% (-2.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 82.0% → 84.6% (+2.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,978,177 | 1,755,121 | +1,223,056 | +69.68% | skill 12/12; base 12/12 |
| claude-code | vfx-sdk-setup-contextual-validate-003 | 254,728 | 75,320 | +179,408 | +238.19% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-explicit-install-001 | 392,038 | 294,703 | +97,335 | +33.03% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-general-setup-012 | 515,933 | 367,623 | +148,310 | +40.34% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-implicit-samples-002 | 147,721 | 76,398 | +71,323 | +93.36% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-missing-key-005 | 325,167 | 126,734 | +198,433 | +156.57% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-multi-gpu-011 | 188,111 | 100,961 | +87,150 | +86.32% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-negative-code-009 | 109,261 | 84,563 | +24,698 | +29.21% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-negative-cuda-006 | 25,306 | 25,259 | +47 | +0.19% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-negative-error-008 | 102,374 | 75,547 | +26,827 | +35.51% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-negative-run-007 | 101,816 | 100,000 | +1,816 | +1.82% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-triton-client-004 | 632,785 | 326,935 | +305,850 | +93.55% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-setup-waiver-no-key-010 | 182,937 | 101,078 | +81,859 | +80.99% | skill 1/1; base 1/1 |
| codex | All cases | 957,671 | 1,253,620 | -295,949 | -23.61% | skill 12/12; base 12/12 |
| codex | vfx-sdk-setup-contextual-validate-003 | 58,936 | 58,120 | +816 | +1.40% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-explicit-install-001 | 29,961 | 52,872 | -22,911 | -43.33% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-general-setup-012 | 67,567 | 53,810 | +13,757 | +25.57% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-implicit-samples-002 | 105,931 | 58,095 | +47,836 | +82.34% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-missing-key-005 | 95,873 | 67,047 | +28,826 | +42.99% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-multi-gpu-011 | 160,847 | 558,720 | -397,873 | -71.21% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-negative-code-009 | 50,971 | 44,222 | +6,749 | +15.26% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-negative-cuda-006 | 22,095 | 17,624 | +4,471 | +25.37% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-negative-error-008 | 17,917 | 17,732 | +185 | +1.04% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-negative-run-007 | 56,322 | 41,856 | +14,466 | +34.56% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-triton-client-004 | 97,695 | 209,413 | -111,718 | -53.35% | skill 1/1; base 1/1 |
| codex | vfx-sdk-setup-waiver-no-key-010 | 193,556 | 74,109 | +119,447 | +161.18% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 3,935,848 | 3,008,741 | +927,107 | +30.81% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 4 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: never ask the user (`SKILL.md:81`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without approval (`SKILL.md:131`)
- **LOW** QUALITY/quality_discoverability: Description very long (346 chars, recommend 50-150) (`skills/ai4m-vfx-sdk-setup/SKILL.md`)
- **LOW** SCHEMA/author_format: Author must be of the form 'Name <email@host>' (`skills/ai4m-vfx-sdk-setup/SKILL.md`)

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
