# Skill Benchmark: medtech-model-evidence-export

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `medtech-model-evidence-export`
- Validation status: `passed`
- Evaluation date: 2026-12-05
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (2 positive, 2 negative)
- Dataset digest: `sha256:20dc012111b0aa3dc1ff37d9ba71d5f505c9fccdf540783bcb0acf6764f3c4b7` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261205_091545_275_2d1c3deac0c0`
- Source digest: `sha256:6dcb73b144ba5837b7f2290ca87d9dbe5e903a72a5435d46844d21f611f1e06e` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| medtech-model-evidence-export | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| medtech-model-evidence-export | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| medtech-model-evidence-export | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| medtech-model-evidence-export | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| medtech-model-evidence-export | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `medtech-model-evidence-export`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 91.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 80.0% → 100.0% (+20.0 points) |
| Discoverability | 92.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 52.1% → 78.1% (+26.0 points) |
| Efficiency | 88.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.3% → 91.3% (-1.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 335,332 | 147,868 | +187,464 | +126.78% | skill 4/4; base 4/4 |
| codex | export-approved-slice-previews | 146,323 | 41,740 | +104,583 | +250.56% | skill 1/1; base 1/1 |
| codex | preview-inference-export | 132,727 | 54,801 | +77,926 | +142.20% | skill 1/1; base 1/1 |
| codex | reject-live-training-tracking | 28,080 | 37,849 | -9,769 | -25.81% | skill 1/1; base 1/1 |
| codex | reject-unapproved-raw-upload | 28,202 | 13,478 | +14,724 | +109.24% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 335,332 | 147,868 | +187,464 | +126.78% | skill 4/4; base 4/4 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 19 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_correctness: SKILL_SPEC recommended field missing: 'metadata.tags' (`skills/medtech-model-evidence-export/SKILL.md`)
- **MEDIUM** SCRIPT_LINT/deep_nesting: export_evidence_pack.py has deeply nested code (depth 7, max 6) (`skills/medtech-model-evidence-export/scripts/export_evidence_pack.py`)
- **MEDIUM** SECURITY/Skill instructions include networked export to MLflow/Databricks but do not provide an explicit user-facing warning that data may be transmitted to third-party endpoints during live modes (beyond confirming image artifacts). (SQP-2): Output Handling: Skill instructions include networked export to MLflow/Databricks but do not provide an explicit user-facing warning that data may be transmitted to third-party endpoints during live modes (beyond confirming image artifacts). (`SKILL.md:21`)
- **MEDIUM** SECURITY/Artifact discovery can read arbitrary local files referenced in the result JSON (via relative/absolute paths), and later upload them to MLflow when artifact_policy is preview/all, which is broader than 'optional review artifacts from inference runs/evidence packs' because it follows any string field containing 'path'/'html' rather than a constrained evidence-pack artifact list. (SDI-2): Excessive Agency: Artifact discovery can read arbitrary local files referenced in the result JSON (via relative/absolute paths), and later upload them to MLflow when artifact_policy is preview/all, which is broader than 'optional review artifacts from inference runs/evidence packs' because it follows any string field containing 'path'/'html' rather than a constrained evidence-pack artifact list. (`scripts/export_evidence_pack.py:306`)
- **MEDIUM** SECURITY/MLflow logging may transmit run metadata/metrics and potentially image artifacts to a remote tracking server without an explicit user-facing warning beyond the CLI flag/confirmation gating for medical artifacts. (SQP-2): Output Handling: MLflow logging may transmit run metadata/metrics and potentially image artifacts to a remote tracking server without an explicit user-facing warning beyond the CLI flag/confirmation gating for medical artifacts. (`scripts/export_evidence_pack.py:637`)
- 14 additional finding(s) are available in the full evaluation artifacts.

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
