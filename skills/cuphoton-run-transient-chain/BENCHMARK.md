# Skill Benchmark: cuphoton-run-transient-chain

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-run-transient-chain`
- Validation status: `passed`
- Evaluation date: 2026-12-03
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:e15b665b37c3e5d04d7db296dff97e91fee56906559a0d01798f7838852bfd43` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261203_005105_965_6dfe793fe3db`
- Source digest: `sha256:d310f0820428b8733c7136b63cdbe2af351998c14508a9a5ef38c05ca8492fa2` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-run-transient-chain | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-run-transient-chain | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-run-transient-chain`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 86.8% — baseline ran, but no comparable score was available; uplift unavailable | 77.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 75.0% → 75.0% (±0.0 points) | 70.8% → 62.5% (-8.3 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 89.0% — baseline ran, but no comparable score was available; uplift unavailable | 80.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 91.7% → 91.7% (±0.0 points) | 85.8% → 81.7% (-4.1 points) |
| Efficiency | 78.5% — baseline ran, but no comparable score was available; uplift unavailable | 64.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 84.2% → 88.7% (+4.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 79.7% → 79.6% (-0.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 5,353,450 | 10,283,155 | -4,929,705 | -47.94% | skill 12/12; base 12/12 |
| claude-code | 01-describe-mef-target | 421,477 | 901,943 | -480,466 | -53.27% | skill 1/1; base 1/1 |
| claude-code | 02-which-fluxes-to-quote | 296,632 | 834,580 | -537,948 | -64.46% | skill 1/1; base 1/1 |
| claude-code | 03-mask-bits-policy | 410,415 | 572,806 | -162,391 | -28.35% | skill 1/1; base 1/1 |
| claude-code | 04-second-detector-in-mosaic | 477,307 | 903,734 | -426,427 | -47.19% | skill 1/1; base 1/1 |
| claude-code | 05-reference-already-on-target-grid | 624,165 | 1,344,190 | -720,025 | -53.57% | skill 1/1; base 1/1 |
| claude-code | 06-preflight-selections-and-command | 756,012 | 1,073,868 | -317,856 | -29.60% | skill 1/1; base 1/1 |
| claude-code | 07-config-for-small-cutouts | 880,659 | 1,283,548 | -402,889 | -31.39% | skill 1/1; base 1/1 |
| claude-code | 08-launch-on-multi-gpu-node | 79,727 | 1,094,743 | -1,015,016 | -92.72% | skill 1/1; base 1/1 |
| claude-code | 09-which-reference-keeps-error-bars | 706,172 | 1,550,412 | -844,240 | -54.45% | skill 1/1; base 1/1 |
| claude-code | 10-read-catalog-and-summary | 184,509 | 212,418 | -27,909 | -13.14% | skill 1/1; base 1/1 |
| claude-code | 11-cutout-statistics-only | 297,066 | 289,619 | +7,447 | +2.57% | skill 1/1; base 1/1 |
| claude-code | 12-wcs-scale-for-other-pipeline | 219,309 | 221,294 | -1,985 | -0.90% | skill 1/1; base 1/1 |
| codex | All cases | 8,392,452 | 7,212,394 | +1,180,058 | +16.36% | skill 12/12; base 12/12 |
| codex | 01-describe-mef-target | 690,145 | 749,452 | -59,307 | -7.91% | skill 1/1; base 1/1 |
| codex | 02-which-fluxes-to-quote | 123,088 | 128,277 | -5,189 | -4.05% | skill 1/1; base 1/1 |
| codex | 03-mask-bits-policy | 673,433 | 516,408 | +157,025 | +30.41% | skill 1/1; base 1/1 |
| codex | 04-second-detector-in-mosaic | 1,135,857 | 781,751 | +354,106 | +45.30% | skill 1/1; base 1/1 |
| codex | 05-reference-already-on-target-grid | 1,264,134 | 1,314,958 | -50,824 | -3.87% | skill 1/1; base 1/1 |
| codex | 06-preflight-selections-and-command | 1,023,078 | 688,933 | +334,145 | +48.50% | skill 1/1; base 1/1 |
| codex | 07-config-for-small-cutouts | 1,101,944 | 824,929 | +277,015 | +33.58% | skill 1/1; base 1/1 |
| codex | 08-launch-on-multi-gpu-node | 69,994 | 66,854 | +3,140 | +4.70% | skill 1/1; base 1/1 |
| codex | 09-which-reference-keeps-error-bars | 1,919,715 | 1,727,938 | +191,777 | +11.10% | skill 1/1; base 1/1 |
| codex | 10-read-catalog-and-summary | 112,222 | 129,707 | -17,485 | -13.48% | skill 1/1; base 1/1 |
| codex | 11-cutout-statistics-only | 172,768 | 162,844 | +9,924 | +6.09% | skill 1/1; base 1/1 |
| codex | 12-wcs-scale-for-other-pipeline | 106,074 | 120,343 | -14,269 | -11.86% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 13,745,902 | 17,495,549 | -3,749,647 | -21.43% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (399 chars, recommend 50-150) (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-run-transient-chain/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-run-transient-chain/SKILL.md`)
- 2 additional finding(s) are available in the full evaluation artifacts.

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
