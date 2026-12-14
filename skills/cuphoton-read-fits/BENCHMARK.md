# Skill Benchmark: cuphoton-read-fits

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-read-fits`
- Validation status: `passed`
- Evaluation date: 2026-12-03
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:d7a04cddc021634d9a49b7360cebd0021300c6fbdbe76a8a1862bf5f5b3e3f5c` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261203_202907_264_6680274daf86`
- Source digest: `sha256:d67a801b7a4ed029de568765c5e7a9c9d26cd751fe1e43e988fd2e0c3a3d5f9b` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-read-fits | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-read-fits | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-read-fits`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 94.5% — baseline ran, but no comparable score was available; uplift unavailable | 85.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) | 83.3% → 75.0% (-8.3 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 96.0% — baseline ran, but no comparable score was available; uplift unavailable | 88.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Efficiency | 76.5% — baseline ran, but no comparable score was available; uplift unavailable | 61.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 92.8% → 95.8% (+3.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.7% → 88.9% (+2.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,919,336 | 4,304,184 | -1,384,848 | -32.17% | skill 12/12; base 12/12 |
| claude-code | 01-inventory-image-hdus | 309,962 | 435,752 | -125,790 | -28.87% | skill 1/1; base 1/1 |
| claude-code | 02-science-cutout-iraf-section | 235,723 | 364,846 | -129,123 | -35.39% | skill 1/1; base 1/1 |
| claude-code | 03-uint32-quality-high-bit | 235,255 | 416,230 | -180,975 | -43.48% | skill 1/1; base 1/1 |
| claude-code | 04-blank-quality-plane-float | 228,424 | 382,427 | -154,003 | -40.27% | skill 1/1; base 1/1 |
| claude-code | 05-cutout-wcs-origin-shift | 310,487 | 466,847 | -156,360 | -33.49% | skill 1/1; base 1/1 |
| claude-code | 06-two-science-candidates | 228,358 | 417,964 | -189,606 | -45.36% | skill 1/1; base 1/1 |
| claude-code | 07-default-reader-on-gpu-node | 269,902 | 325,835 | -55,933 | -17.17% | skill 1/1; base 1/1 |
| claude-code | 08-compressed-eligibility-and-joint-request | 267,488 | 362,290 | -94,802 | -26.17% | skill 1/1; base 1/1 |
| claude-code | 09-explicit-xdr-and-device-without-cuda | 308,811 | 393,637 | -84,826 | -21.55% | skill 1/1; base 1/1 |
| claude-code | 10-stamp-sky-position-lookup-table | 231,542 | 449,026 | -217,484 | -48.43% | skill 1/1; base 1/1 |
| claude-code | 11-binary-table-column-mean | 258,014 | 254,104 | +3,910 | +1.54% | skill 1/1; base 1/1 |
| claude-code | 12-edit-header-keyword | 35,370 | 35,226 | +144 | +0.41% | skill 1/1; base 1/1 |
| codex | All cases | 2,036,541 | 2,572,646 | -536,105 | -20.84% | skill 12/12; base 12/12 |
| codex | 01-inventory-image-hdus | 180,896 | 242,207 | -61,311 | -25.31% | skill 1/1; base 1/1 |
| codex | 02-science-cutout-iraf-section | 172,472 | 208,763 | -36,291 | -17.38% | skill 1/1; base 1/1 |
| codex | 03-uint32-quality-high-bit | 128,753 | 204,360 | -75,607 | -37.00% | skill 1/1; base 1/1 |
| codex | 04-blank-quality-plane-float | 185,138 | 232,144 | -47,006 | -20.25% | skill 1/1; base 1/1 |
| codex | 05-cutout-wcs-origin-shift | 238,681 | 358,337 | -119,656 | -33.39% | skill 1/1; base 1/1 |
| codex | 06-two-science-candidates | 125,251 | 172,962 | -47,711 | -27.58% | skill 1/1; base 1/1 |
| codex | 07-default-reader-on-gpu-node | 275,943 | 224,316 | +51,627 | +23.02% | skill 1/1; base 1/1 |
| codex | 08-compressed-eligibility-and-joint-request | 201,390 | 293,331 | -91,941 | -31.34% | skill 1/1; base 1/1 |
| codex | 09-explicit-xdr-and-device-without-cuda | 253,631 | 169,024 | +84,607 | +50.06% | skill 1/1; base 1/1 |
| codex | 10-stamp-sky-position-lookup-table | 132,307 | 338,009 | -205,702 | -60.86% | skill 1/1; base 1/1 |
| codex | 11-binary-table-column-mean | 124,660 | 111,826 | +12,834 | +11.48% | skill 1/1; base 1/1 |
| codex | 12-edit-header-keyword | 17,419 | 17,367 | +52 | +0.30% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,955,877 | 6,876,830 | -1,920,953 | -27.93% | skill 24/24; base 24/24 |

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

- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-read-fits/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-read-fits/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description doesn't mention WHEN to use this skill (`skills/cuphoton-read-fits/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-read-fits/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No prerequisites/requirements documented (`skills/cuphoton-read-fits/SKILL.md`)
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
