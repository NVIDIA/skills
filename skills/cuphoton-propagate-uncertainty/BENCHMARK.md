# Skill Benchmark: cuphoton-propagate-uncertainty

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-propagate-uncertainty`
- Validation status: `passed`
- Evaluation date: 2026-12-03
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:342ce010f8ff17f35472a2319f8598176b79128590a176702f6e3861a8e92ecf` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261203_005244_961_eb24265b8051`
- Source digest: `sha256:1846c2f0ca8110cf222eb1f617b61623d2b8fa4f5a39d77482f21bb680561fb0` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-propagate-uncertainty | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-propagate-uncertainty | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-propagate-uncertainty`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 95.6% — baseline ran, but no comparable score was available; uplift unavailable | 83.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 70.8% → 70.8% (±0.0 points) |
| Correctness | 95.0% → 100.0% (+5.0 points) | 95.0% → 100.0% (+5.0 points) |
| Discoverability | 95.5% — baseline ran, but no comparable score was available; uplift unavailable | 87.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 86.9% → 99.0% (+12.1 points) | 84.4% → 97.1% (+12.7 points) |
| Efficiency | 83.3% — baseline ran, but no comparable score was available; uplift unavailable | 62.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 86.5% → 92.0% (+5.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 77.9% → 81.8% (+3.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,486,731 | 7,057,894 | -3,571,163 | -50.60% | skill 12/12; base 12/12 |
| claude-code | 01-weight-map-flux-error | 398,385 | 433,860 | -35,475 | -8.18% | skill 1/1; base 1/1 |
| claude-code | 02-closed-form-shifted-reference | 465,042 | 1,062,904 | -597,862 | -56.25% | skill 1/1; base 1/1 |
| claude-code | 03-measured-factor-resampled-image | 448,296 | 789,579 | -341,283 | -43.22% | skill 1/1; base 1/1 |
| claude-code | 04-rotated-grid-undefined-factor | 362,549 | 1,333,294 | -970,745 | -72.81% | skill 1/1; base 1/1 |
| claude-code | 05-dipole-without-variance-plane | 448,045 | 555,436 | -107,391 | -19.33% | skill 1/1; base 1/1 |
| claude-code | 06-factor-for-weighted-forced-flux | 401,354 | 718,721 | -317,367 | -44.16% | skill 1/1; base 1/1 |
| claude-code | 07-factor-below-one | 256,913 | 674,617 | -417,704 | -61.92% | skill 1/1; base 1/1 |
| claude-code | 08-budget-excluded-correlation | 181,455 | 525,999 | -344,544 | -65.50% | skill 1/1; base 1/1 |
| claude-code | 09-budget-invalid-row-and-sky-term | 179,390 | 378,730 | -199,340 | -52.63% | skill 1/1; base 1/1 |
| claude-code | 10-disabled-budget | 128,074 | 367,745 | -239,671 | -65.17% | skill 1/1; base 1/1 |
| claude-code | 11-bootstrap-median-interval | 107,005 | 106,533 | +472 | +0.44% | skill 1/1; base 1/1 |
| claude-code | 12-ensemble-surrogate-spread | 110,223 | 110,476 | -253 | -0.23% | skill 1/1; base 1/1 |
| codex | All cases | 4,338,260 | 5,969,780 | -1,631,520 | -27.33% | skill 12/12; base 12/12 |
| codex | 01-weight-map-flux-error | 284,479 | 427,909 | -143,430 | -33.52% | skill 1/1; base 1/1 |
| codex | 02-closed-form-shifted-reference | 594,101 | 827,890 | -233,789 | -28.24% | skill 1/1; base 1/1 |
| codex | 03-measured-factor-resampled-image | 564,095 | 689,998 | -125,903 | -18.25% | skill 1/1; base 1/1 |
| codex | 04-rotated-grid-undefined-factor | 530,709 | 1,014,736 | -484,027 | -47.70% | skill 1/1; base 1/1 |
| codex | 05-dipole-without-variance-plane | 493,437 | 390,678 | +102,759 | +26.30% | skill 1/1; base 1/1 |
| codex | 06-factor-for-weighted-forced-flux | 419,082 | 573,121 | -154,039 | -26.88% | skill 1/1; base 1/1 |
| codex | 07-factor-below-one | 491,791 | 491,675 | +116 | +0.02% | skill 1/1; base 1/1 |
| codex | 08-budget-excluded-correlation | 148,010 | 498,511 | -350,501 | -70.31% | skill 1/1; base 1/1 |
| codex | 09-budget-invalid-row-and-sky-term | 276,080 | 317,102 | -41,022 | -12.94% | skill 1/1; base 1/1 |
| codex | 10-disabled-budget | 415,026 | 622,986 | -207,960 | -33.38% | skill 1/1; base 1/1 |
| codex | 11-bootstrap-median-interval | 55,505 | 55,279 | +226 | +0.41% | skill 1/1; base 1/1 |
| codex | 12-ensemble-surrogate-spread | 65,945 | 59,895 | +6,050 | +10.10% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 7,824,991 | 13,027,674 | -5,202,683 | -39.94% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 8 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (390 chars, recommend 50-150) (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-propagate-uncertainty/SKILL.md`)
- 3 additional finding(s) are available in the full evaluation artifacts.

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
