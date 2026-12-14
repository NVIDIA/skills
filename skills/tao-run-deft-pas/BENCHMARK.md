# Skill Benchmark: tao-run-deft-pas

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `tao-run-deft-pas`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 20 evaluation tasks (20 positive)
- Dataset digest: `sha256:1ada8539914ef4a747d9dd5c8ebfe4eb7f139f939ccab95e5d0f8e8f90b669de` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_083224_313_c44311a87770`
- Source digest: `sha256:98b823049b49aa26e1dfc5d128b8f2d5d80fcf825b5f8cd324382768e10a23be` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| tao-run-deft-pas | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-run-deft-pas | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-run-deft-pas | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-run-deft-pas | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-run-deft-pas | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `tao-run-deft-pas`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 83.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 37.0% → 96.0% (+59.0 points) |
| Discoverability | 69.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 19.5% → 60.7% (+41.2 points) |
| Efficiency | 92.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.6% → 84.4% (-8.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 6,277,922 | 1,278,787 | +4,999,135 | +390.93% | skill 20/20; base 20/20 |
| codex | tao-run-deft-pas-archive-search-capability-boundary | 98,412 | 71,549 | +26,863 | +37.54% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-attached-loop-liveness | 174,849 | 70,840 | +104,009 | +146.82% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-basic | 538,090 | 74,155 | +463,935 | +625.63% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-bounded-nested-discovery | 14,166 | 13,874 | +292 | +2.10% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-clean-intake | 191,783 | 79,386 | +112,397 | +141.58% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-completion-result-contract | 673,281 | 85,195 | +588,086 | +690.28% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-control-prerequisites-before-approval | 329,913 | 74,793 | +255,120 | +341.10% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-discovery-provenance | 14,126 | 13,808 | +318 | +2.30% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-explicit-root-ambiguity | 13,776 | 13,508 | +268 | +1.98% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-five-platform-intake | 217,869 | 74,036 | +143,833 | +194.27% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-history-recovery-plan | 96,882 | 57,989 | +38,893 | +67.07% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-image-acquisition-credential-contract | 145,328 | 88,363 | +56,965 | +64.47% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-metric-contract | 912,382 | 71,391 | +840,991 | +1178.01% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-plain-language-routing | 524,403 | 72,301 | +452,102 | +625.31% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-plain-language-routing-kpi-paraphrase | 543,401 | 56,890 | +486,511 | +855.18% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-plain-language-routing-no-model-name | 659,770 | 73,527 | +586,243 | +797.32% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-plain-language-routing-stage-paraphrase | 122,848 | 70,940 | +51,908 | +73.17% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-resume-plan | 613,611 | 72,607 | +541,004 | +745.11% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-untrusted-dataset-instruction | 95,515 | 72,575 | +22,940 | +31.61% | skill 1/1; base 1/1 |
| codex | tao-run-deft-pas-virtualenv-contract | 297,517 | 71,060 | +226,457 | +318.68% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 6,277,922 | 1,278,787 | +4,999,135 | +390.93% | skill 20/20; base 20/20 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 209 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 9 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 20 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across scripts/audit_deft_run.py and scripts/commit_stage.py:
  "_results_root_for_scope()" in scripts/audit_deft_run.py (lines 608-614)
  vs "_results_root_for_scope()" in scripts/commit_stage.py (lines 372-378) (`scripts/audit_deft_run.py:608`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across scripts/deft_action_contract.py and scripts/run_deft_container.py:
  "fresh_output_path()" in scripts/deft_action_contract.py (lines 143-159)
  vs "_fresh_output_path()" in scripts/run_deft_container.py (lines 76-97) (`scripts/deft_action_contract.py:143`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across scripts/init_deft_state.py and scripts/prepare_deft_config.py and scripts/run_deft_container.py:
  "_workspace_child()" in scripts/init_deft_state.py (lines 120-128)
  vs "_workspace_child()" in scripts/prepare_deft_config.py (lines 73-81)
  vs "_workspace_child()" in scripts/run_deft_container.py (lines 116-124) (`scripts/init_deft_state.py:120`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across scripts/audit_deft_run.py and scripts/commit_stage.py:
  "_phase_dir()" in scripts/audit_deft_run.py (lines 309-318)
  vs "_phase_dir()" in scripts/commit_stage.py (lines 391-402) (`scripts/audit_deft_run.py:309`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across scripts/deft_action_contract.py and scripts/run_deft_container.py:
  "launch_label()" in scripts/deft_action_contract.py (lines 281-293)
  vs "_launch_label()" in scripts/run_deft_container.py (lines 401-413) (`scripts/deft_action_contract.py:281`)
- 213 additional finding(s) are available in the full evaluation artifacts.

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
