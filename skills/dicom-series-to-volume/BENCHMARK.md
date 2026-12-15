# Skill Benchmark: dicom-series-to-volume

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dicom-series-to-volume`
- Validation status: `passed`
- Evaluation date: 2026-12-15
- Evaluator version: `1.6.16`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 2 evaluation tasks (1 positive, 1 negative)
- Dataset digest: `sha256:bfacb419e825a1845f5733e67b39a317b761af0a12a5e2b640238ea1106733e4` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261215_154829_271_5e1e46a8fc96`
- Source digest: `sha256:99a31f0d4803aa11ea486203f5a92dd59c81ec9f9e3e9db72064718359dd6a90` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| dicom-series-to-volume | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dicom-series-to-volume | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dicom-series-to-volume | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dicom-series-to-volume | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| dicom-series-to-volume | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `dicom-series-to-volume`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 86.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 90.0% → 90.0% (±0.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 56.3% → 56.3% (±0.0 points) |
| Efficiency | 95.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.3% → 90.9% (-0.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 118,576 | 79,700 | +38,876 | +48.78% | skill 2/2; base 2/2 |
| codex | convert-ct-series-to-nifti | 86,051 | 58,467 | +27,584 | +47.18% | skill 1/1; base 1/1 |
| codex | reject-mixed-series-assumption | 32,525 | 21,233 | +11,292 | +53.18% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 118,576 | 79,700 | +38,876 | +48.78% | skill 2/2; base 2/2 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 13 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 2 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/Skill instructions describe file-destructive behavior (fixture generator replaces .dcm files) but do not include an explicit warning/confirmation step in the instructions section. (SQP-2): Output Handling: Skill instructions describe file-destructive behavior (fixture generator replaces .dcm files) but do not include an explicit warning/confirmation step in the instructions section. (`SKILL.md:31`)
- **MEDIUM** SECURITY/Deletes existing .dcm files in the output directory without an explicit warning/confirmation in code comments or prompts. (SQP-2): Output Handling: Deletes existing .dcm files in the output directory without an explicit warning/confirmation in code comments or prompts. (`fixtures/generate_fixtures.py:131`)
- **MEDIUM** SECURITY/Writes output NIfTI file to disk without any explicit user-facing warning/confirmation that a file will be created/overwritten. (SQP-2): Output Handling: Writes output NIfTI file to disk without any explicit user-facing warning/confirmation that a file will be created/overwritten. (`scripts/series_to_volume.py:193`)
- **MEDIUM** SECURITY/Skill prints selected DICOM header fields (including Study/Series descriptions, UIDs, and StudyDate) to stdout as JSON, which is a broader metadata-extraction/reporting capability than is justified by the stated purpose of DICOM→NIfTI conversion and geometry/header report for engineering verification. (SDI-2): Excessive Agency: Skill prints selected DICOM header fields (including Study/Series descriptions, UIDs, and StudyDate) to stdout as JSON, which is a broader metadata-extraction/reporting capability than is justified by the stated purpose of DICOM→NIfTI conversion and geometry/header report for engineering verification. (`scripts/series_to_volume.py:206`)
- **MEDIUM** SECURITY/Prints selected DICOM header fields (e.g., Study/Series descriptions and StudyDate) in JSON output without an explicit warning that metadata may be sensitive. (SQP-2): Output Handling: Prints selected DICOM header fields (e.g., Study/Series descriptions and StudyDate) in JSON output without an explicit warning that metadata may be sensitive. (`scripts/series_to_volume.py:206`)
- 8 additional finding(s) are available in the full evaluation artifacts.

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
