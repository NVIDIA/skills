# Skill Benchmark: tao-finetune-huggingface-model

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `tao-finetune-huggingface-model`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (4 positive)
- Dataset digest: `sha256:267c0d19832b48dec40ccdf3b623190567f2ab6f10fefea5d8b062538759d8a3` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_091856_313_d5d0d389a2f5`
- Source digest: `sha256:008d43a64b941fbcb5a9feda8be0b89212cc3654b16b57577926081cd6a4188f` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| tao-finetune-huggingface-model | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-huggingface-model | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-huggingface-model | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-huggingface-model | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-finetune-huggingface-model | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `tao-finetune-huggingface-model`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 81.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 50.0% → 80.0% (+30.0 points) |
| Discoverability | 67.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 26.0% → 66.7% (+40.7 points) |
| Efficiency | 93.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.7% → 86.2% (-6.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 810,317 | 232,213 | +578,104 | +248.95% | skill 4/4; base 4/4 |
| codex | tao-finetune-huggingface-model-basic | 489,407 | 71,844 | +417,563 | +581.21% | skill 1/1; base 1/1 |
| codex | tao-finetune-huggingface-model-dedicated-routing | 149,522 | 72,649 | +76,873 | +105.81% | skill 1/1; base 1/1 |
| codex | tao-finetune-huggingface-model-dedicated-routing-non-cosmos | 13,948 | 13,570 | +378 | +2.79% | skill 1/1; base 1/1 |
| codex | tao-finetune-huggingface-model-unclaimed-routing | 157,440 | 74,150 | +83,290 | +112.33% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 810,317 | 232,213 | +578,104 | +248.95% | skill 4/4; base 4/4 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 85 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 19 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found within references/cv-scripts.md:
  "## run_eval.py (NOT `evaluate.py` — collides with HF `evaluate` library)" in references/cv-scripts.md (lines 637-643)
  vs "## inference.py" in references/cv-scripts.md (lines 739-745) (`references/cv-scripts.md:637`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/workflow-push-rerun.md:
  "## Communication style" in SKILL.md (lines 373-378)
  vs "## Communication style" in references/workflow-push-rerun.md (lines 63-68) (`SKILL.md:373`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/workflow-intake-preflight.md:
  "## Workflow — 6 steps" in SKILL.md (lines 167-170)
  vs "## Workflow — 6 steps" in references/workflow-intake-preflight.md (lines 192-195) (`SKILL.md:167`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cv-scripts.md and references/testing.md and references/vlm-scripts.md:
  "## train.py" in references/cv-scripts.md (lines 465-483)
  vs "## test_smoke.py Template (1-step training smoke)" in references/testing.md (lines 449-456)
  vs "## train.py" in references/vlm-scripts.md (lines 409-426) (`references/cv-scripts.md:465`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/workflow-intake-preflight.md:
  "## Inputs" in SKILL.md (lines 61-96)
  vs "## Inputs" in references/workflow-intake-preflight.md (lines 46-81) (`SKILL.md:61`)
- 99 additional finding(s) are available in the full evaluation artifacts.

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
