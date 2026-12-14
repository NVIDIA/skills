# Skill Benchmark: cuphoton-discover

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `cuphoton-discover`
- Validation status: `passed`
- Evaluation date: 2026-12-03
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 12 evaluation tasks (10 positive, 2 negative)
- Dataset digest: `sha256:af5485a50fa001bd78993b0f80427137f66ff7dbc0d350903c86301130b6ffaa` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261203_202842_264_b3104fac18b0`
- Source digest: `sha256:9b9e9feada90d99ff78366cd4751abf767342d02a6ae7c89e849f29be52f66fa` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| cuphoton-discover | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| cuphoton-discover | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `cuphoton-discover`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 92.7% — baseline ran, but no comparable score was available; uplift unavailable | 79.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 95.8% → 100.0% (+4.2 points) | 83.3% → 62.5% (-20.8 points) |
| Correctness | 85.0% → 98.3% (+13.3 points) | 96.7% → 100.0% (+3.3 points) |
| Discoverability | 96.2% — baseline ran, but no comparable score was available; uplift unavailable | 85.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 77.5% → 95.0% (+17.5 points) | 78.3% → 89.2% (+10.9 points) |
| Efficiency | 74.1% — baseline ran, but no comparable score was available; uplift unavailable | 62.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 87.4% → 91.8% (+4.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 76.2% → 81.1% (+4.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 4,457,129 | 6,587,766 | -2,130,637 | -32.34% | skill 12/12; base 12/12 |
| claude-code | 01-find-what-changed | 402,834 | 1,228,913 | -826,079 | -67.22% | skill 1/1; base 1/1 |
| claude-code | 02-gpu-decode-rice-mosaic | 397,278 | 1,163,504 | -766,226 | -65.86% | skill 1/1; base 1/1 |
| claude-code | 03-flux-with-error-bars | 346,705 | 621,851 | -275,146 | -44.25% | skill 1/1; base 1/1 |
| claude-code | 04-four-gpus-subtraction | 683,126 | 502,696 | +180,430 | +35.89% | skill 1/1; base 1/1 |
| claude-code | 05-sensor-recording-delay | 339,548 | 584,655 | -245,107 | -41.92% | skill 1/1; base 1/1 |
| claude-code | 06-end-to-end-pipeline-location | 358,541 | 376,547 | -18,006 | -4.78% | skill 1/1; base 1/1 |
| claude-code | 07-coadd-from-stack | 589,595 | 523,305 | +66,290 | +12.67% | skill 1/1; base 1/1 |
| claude-code | 08-affine-transform-no-wcs | 534,866 | 655,490 | -120,624 | -18.40% | skill 1/1; base 1/1 |
| claude-code | 09-plate-solve-before-align | 295,443 | 358,770 | -63,327 | -17.65% | skill 1/1; base 1/1 |
| claude-code | 10-score-fits-on-cpu-pretrained | 436,942 | 500,004 | -63,062 | -12.61% | skill 1/1; base 1/1 |
| claude-code | 11-ddp-validation-metric | 36,918 | 36,921 | -3 | -0.01% | skill 1/1; base 1/1 |
| claude-code | 12-astropy-header-edit | 35,333 | 35,110 | +223 | +0.64% | skill 1/1; base 1/1 |
| codex | All cases | 4,888,723 | 3,930,860 | +957,863 | +24.37% | skill 12/12; base 12/12 |
| codex | 01-find-what-changed | 801,589 | 296,917 | +504,672 | +169.97% | skill 1/1; base 1/1 |
| codex | 02-gpu-decode-rice-mosaic | 455,465 | 602,668 | -147,203 | -24.43% | skill 1/1; base 1/1 |
| codex | 03-flux-with-error-bars | 245,156 | 483,209 | -238,053 | -49.27% | skill 1/1; base 1/1 |
| codex | 04-four-gpus-subtraction | 693,310 | 316,418 | +376,892 | +119.11% | skill 1/1; base 1/1 |
| codex | 05-sensor-recording-delay | 365,360 | 373,476 | -8,116 | -2.17% | skill 1/1; base 1/1 |
| codex | 06-end-to-end-pipeline-location | 751,549 | 376,346 | +375,203 | +99.70% | skill 1/1; base 1/1 |
| codex | 07-coadd-from-stack | 578,932 | 516,258 | +62,674 | +12.14% | skill 1/1; base 1/1 |
| codex | 08-affine-transform-no-wcs | 278,077 | 261,311 | +16,766 | +6.42% | skill 1/1; base 1/1 |
| codex | 09-plate-solve-before-align | 290,781 | 359,827 | -69,046 | -19.19% | skill 1/1; base 1/1 |
| codex | 10-score-fits-on-cpu-pretrained | 383,936 | 300,352 | +83,584 | +27.83% | skill 1/1; base 1/1 |
| codex | 11-ddp-validation-metric | 27,063 | 26,758 | +305 | +1.14% | skill 1/1; base 1/1 |
| codex | 12-astropy-header-edit | 17,505 | 17,320 | +185 | +1.07% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 9,345,852 | 10,518,626 | -1,172,774 | -11.15% | skill 24/24; base 24/24 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 7 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 12 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/ROUTING.md:
  "## Where the obvious guess is wrong" in SKILL.md (lines 127-196)
  vs "## Entry points by task" in references/ROUTING.md (lines 42-61) (`SKILL.md:127`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/cuphoton-discover/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/cuphoton-discover/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (389 chars, recommend 50-150) (`skills/cuphoton-discover/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: No '## Purpose' section (`skills/cuphoton-discover/SKILL.md`)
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
