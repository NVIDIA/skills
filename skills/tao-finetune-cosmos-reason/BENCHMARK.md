# Skill Benchmark: tao-finetune-cosmos-reason

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `tao-finetune-cosmos-reason`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 7 evaluation tasks (7 positive)
- Dataset digest: `sha256:93137d15528f034cb739b01201548c4d095da20778666cc233a5353b980b0c20` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_083503_397_2ffb30e15fa7`
- Source digest: `sha256:32c2ff76176c1bb2b5e2d7b1c8d9939e98ce29e0f4cba0100a9c7d1d2452f77c` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| tao-finetune-cosmos-reason | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-cosmos-reason | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-cosmos-reason | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-cosmos-reason | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-cosmos-reason | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `tao-finetune-cosmos-reason`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 86.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 45.7% → 94.3% (+48.6 points) |
| Discoverability | 87.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 15.3% → 57.3% (+42.0 points) |
| Efficiency | 91.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.4% → 83.5% (-8.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 2,013,440 | 496,002 | +1,517,438 | +305.93% | skill 7/7; base 7/7 |
| codex | tao-finetune-cosmos-reason-backend-selection | 257,236 | 71,722 | +185,514 | +258.66% | skill 1/1; base 1/1 |
| codex | tao-finetune-cosmos-reason-basic | 390,159 | 74,055 | +316,104 | +426.85% | skill 1/1; base 1/1 |
| codex | tao-finetune-cosmos-reason-container-runtime | 151,026 | 56,806 | +94,220 | +165.86% | skill 1/1; base 1/1 |
| codex | tao-finetune-cosmos-reason-conversation-single-gpu | 388,150 | 58,615 | +329,535 | +562.20% | skill 1/1; base 1/1 |
| codex | tao-finetune-cosmos-reason-dense-sft-parity | 401,194 | 90,439 | +310,755 | +343.61% | skill 1/1; base 1/1 |
| codex | tao-finetune-cosmos-reason-evaluation-inheritance | 149,447 | 73,202 | +76,245 | +104.16% | skill 1/1; base 1/1 |
| codex | tao-finetune-cosmos-reason-framework-status | 276,228 | 71,163 | +205,065 | +288.16% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,013,440 | 496,002 | +1,517,438 | +305.93% | skill 7/7; base 7/7 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 147 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 32 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 7 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cosmos-actions-parameters.md and references/cosmos-reason-parameters.md:
  "### Logging" in references/cosmos-actions-parameters.md (lines 203-206)
  vs "### Logging" in references/cosmos-reason-parameters.md (lines 110-113) (`references/cosmos-actions-parameters.md:203`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cosmos-actions-parameters.md and references/cosmos-reason-parameters.md:
  "## Error Patterns" in references/cosmos-actions-parameters.md (lines 219-222)
  vs "## Error Patterns" in references/cosmos-reason-parameters.md (lines 135-138) (`references/cosmos-actions-parameters.md:219`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cosmos-actions-parameters.md and references/cosmos-reason-parameters.md:
  "## Error Patterns" in references/cosmos-actions-parameters.md (lines 218-218)
  vs "## Error Patterns" in references/cosmos-reason-parameters.md (lines 134-134) (`references/cosmos-actions-parameters.md:218`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cosmos-actions-parameters.md and references/cosmos-reason-parameters.md:
  "## Error Patterns" in references/cosmos-actions-parameters.md (lines 217-217)
  vs "## Error Patterns" in references/cosmos-reason-parameters.md (lines 133-133) (`references/cosmos-actions-parameters.md:217`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cosmos-actions-parameters.md and references/cosmos-reason-parameters.md:
  "## Error Patterns" in references/cosmos-actions-parameters.md (lines 215-215)
  vs "## Error Patterns" in references/cosmos-reason-parameters.md (lines 131-131) (`references/cosmos-actions-parameters.md:215`)
- 174 additional finding(s) are available in the full evaluation artifacts.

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
