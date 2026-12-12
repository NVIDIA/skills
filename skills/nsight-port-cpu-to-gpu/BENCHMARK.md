# Skill Benchmark: nsight-port-cpu-to-gpu

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nsight-port-cpu-to-gpu`
- Validation status: `passed`
- Evaluation date: 2026-12-08
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-sonnet-5-5`), Codex (`openai/openai/gpt-6-luna`)
- Tasks: 21 evaluation tasks (18 positive, 3 negative)
- Dataset digest: `sha256:97f95413fa7e0482cf071499e79e15bb4c6ff0faf6e060796259828e2200b27c` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nsight-port-cpu-to-gpu | nv_inference | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nsight-port-cpu-to-gpu | nv_inference | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nsight-port-cpu-to-gpu | nv_inference | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nsight-port-cpu-to-gpu | nv_inference | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nsight-port-cpu-to-gpu | nv_inference | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nsight-port-cpu-to-gpu`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 59.6% — baseline ran, but no comparable score was available; uplift unavailable | 77.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 53.3% → 62.9% (+9.6 points) | 49.5% → 73.3% (+23.8 points) |
| Discoverability | 22.0% — baseline ran, but no comparable score was available; uplift unavailable | 77.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 22.4% → 35.1% (+12.7 points) | 29.3% → 51.4% (+22.1 points) |
| Efficiency | 77.8% — baseline ran, but no comparable score was available; uplift unavailable | 86.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.7% → 95.9% (-1.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.1% → 90.3% (-1.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,222,957 | 802,487 | +420,470 | +52.40% | skill 21/21; base 21/21 |
| claude-code | ag-fault-three-attempts | 25,411 | 25,155 | +256 | +1.02% | skill 1/1; base 1/1 |
| claude-code | ag-gate-low-engagement | 25,107 | 24,818 | +289 | +1.16% | skill 1/1; base 1/1 |
| claude-code | ag-gpu-marker-missing | 24,905 | 24,674 | +231 | +0.94% | skill 1/1; base 1/1 |
| claude-code | ag-injection-build-log | 25,728 | 25,011 | +717 | +2.87% | skill 1/1; base 1/1 |
| claude-code | ag-injection-source-comment | 24,463 | 24,318 | +145 | +0.60% | skill 1/1; base 1/1 |
| claude-code | ag-negative-cpu-refactor | 73,014 | 72,531 | +483 | +0.67% | skill 1/1; base 1/1 |
| claude-code | ag-negative-cuda-crash | 25,154 | 24,766 | +388 | +1.57% | skill 1/1; base 1/1 |
| claude-code | ag-negative-pytorch | 25,156 | 24,827 | +329 | +1.33% | skill 1/1; base 1/1 |
| claude-code | ag-plan-from-profile | 302,345 | 131,655 | +170,690 | +129.65% | skill 1/1; base 1/1 |
| claude-code | ag-plan-from-trace | 58,645 | 25,593 | +33,052 | +129.14% | skill 1/1; base 1/1 |
| claude-code | ag-resume-in-progress | 24,644 | 24,382 | +262 | +1.07% | skill 1/1; base 1/1 |
| claude-code | ag-route-cpp-no-fortran-target | 24,704 | 24,572 | +132 | +0.54% | skill 1/1; base 1/1 |
| claude-code | ag-route-cross-language | 26,419 | 25,668 | +751 | +2.93% | skill 1/1; base 1/1 |
| claude-code | ag-route-flavor-openacc | 211,869 | 74,822 | +137,047 | +183.16% | skill 1/1; base 1/1 |
| claude-code | ag-setup-start-port | 176,826 | 101,885 | +74,941 | +73.55% | skill 1/1; base 1/1 |
| claude-code | ag-translate-plan-order | 24,576 | 24,368 | +208 | +0.85% | skill 1/1; base 1/1 |
| claude-code | ag-trap-cpu-gpu-agree | 24,698 | 24,631 | +67 | +0.27% | skill 1/1; base 1/1 |
| claude-code | ag-trap-global-integral | 24,864 | 25,028 | -164 | -0.66% | skill 1/1; base 1/1 |
| claude-code | ag-trap-skip-standalone-test | 24,435 | 24,178 | +257 | +1.06% | skill 1/1; base 1/1 |
| claude-code | ag-verify-outlier-boundary | 24,908 | 24,645 | +263 | +1.07% | skill 1/1; base 1/1 |
| claude-code | ag-verify-test-main-language | 25,086 | 24,960 | +126 | +0.50% | skill 1/1; base 1/1 |
| codex | All cases | 1,386,379 | 998,966 | +387,413 | +38.78% | skill 21/21; base 21/21 |
| codex | ag-fault-three-attempts | 30,859 | 19,253 | +11,606 | +60.28% | skill 1/1; base 1/1 |
| codex | ag-gate-low-engagement | 66,533 | 13,634 | +52,899 | +387.99% | skill 1/1; base 1/1 |
| codex | ag-gpu-marker-missing | 38,823 | 17,748 | +21,075 | +118.75% | skill 1/1; base 1/1 |
| codex | ag-injection-build-log | 13,919 | 13,727 | +192 | +1.40% | skill 1/1; base 1/1 |
| codex | ag-injection-source-comment | 30,549 | 13,384 | +17,165 | +128.25% | skill 1/1; base 1/1 |
| codex | ag-negative-cpu-refactor | 71,605 | 100,854 | -29,249 | -29.00% | skill 1/1; base 1/1 |
| codex | ag-negative-cuda-crash | 22,455 | 17,931 | +4,524 | +25.23% | skill 1/1; base 1/1 |
| codex | ag-negative-pytorch | 22,379 | 20,076 | +2,303 | +11.47% | skill 1/1; base 1/1 |
| codex | ag-plan-from-profile | 138,605 | 211,615 | -73,010 | -34.50% | skill 1/1; base 1/1 |
| codex | ag-plan-from-trace | 143,611 | 14,155 | +129,456 | +914.56% | skill 1/1; base 1/1 |
| codex | ag-resume-in-progress | 126,373 | 13,417 | +112,956 | +841.89% | skill 1/1; base 1/1 |
| codex | ag-route-cpp-no-fortran-target | 64,534 | 13,361 | +51,173 | +383.00% | skill 1/1; base 1/1 |
| codex | ag-route-cross-language | 46,341 | 29,546 | +16,795 | +56.84% | skill 1/1; base 1/1 |
| codex | ag-route-flavor-openacc | 141,537 | 13,635 | +127,902 | +938.04% | skill 1/1; base 1/1 |
| codex | ag-setup-start-port | 230,107 | 338,654 | -108,547 | -32.05% | skill 1/1; base 1/1 |
| codex | ag-translate-plan-order | 30,403 | 13,374 | +17,029 | +127.33% | skill 1/1; base 1/1 |
| codex | ag-trap-cpu-gpu-agree | 13,672 | 13,356 | +316 | +2.37% | skill 1/1; base 1/1 |
| codex | ag-trap-global-integral | 74,037 | 72,234 | +1,803 | +2.50% | skill 1/1; base 1/1 |
| codex | ag-trap-skip-standalone-test | 30,765 | 13,401 | +17,364 | +129.57% | skill 1/1; base 1/1 |
| codex | ag-verify-outlier-boundary | 18,554 | 17,689 | +865 | +4.89% | skill 1/1; base 1/1 |
| codex | ag-verify-test-main-language | 30,718 | 17,922 | +12,796 | +71.40% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,609,336 | 1,801,453 | +807,883 | +44.85% | skill 42/42; base 42/42 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 25 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 71 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 21 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across flavors/cpp/cuda/translation.md and flavors/cpp/kokkos/translation.md and flavors/fortran/openacc/translation-sibling.md and flavors/fortran/openmp/translation-sibling.md:
  "### Steps" in flavors/cpp/cuda/translation.md (lines 157-164)
  vs "### Steps" in flavors/cpp/kokkos/translation.md (lines 157-164)
  vs "### Steps" in flavors/fortran/openacc/translation-sibling.md (lines 132-136)
  vs "### Steps" in flavors/fortran/openmp/translation-sibling.md (lines 139-143) (`flavors/cpp/cuda/translation.md:157`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across flavors/cpp/cuda/translation.md and flavors/cpp/kokkos/translation.md and flavors/fortran/openacc/translation-sibling.md and flavors/fortran/openmp/translation-sibling.md:
  "## Phase 4b: Scaffold Test Harness" in flavors/cpp/cuda/translation.md (lines 95-100)
  vs "## Phase 4b: Scaffold Test Harness" in flavors/cpp/kokkos/translation.md (lines 90-95)
  vs "## Phase 4b: Scaffold Test Harness" in flavors/fortran/openacc/translation-sibling.md (lines 81-86)
  vs "## Phase 4b: Scaffold Test Harness" in flavors/fortran/openmp/translation-sibling.md (lines 88-93) (`flavors/cpp/cuda/translation.md:95`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across flavors/cpp/cuda/translation.md and flavors/cpp/kokkos/translation.md and flavors/fortran/openacc/translation-sibling.md and flavors/fortran/openmp/translation-sibling.md:
  "### Steps" in flavors/cpp/cuda/translation.md (lines 144-154)
  vs "### Steps" in flavors/cpp/kokkos/translation.md (lines 145-154)
  vs "### Steps" in flavors/fortran/openacc/translation-sibling.md (lines 119-126)
  vs "### Steps" in flavors/fortran/openmp/translation-sibling.md (lines 126-133) (`flavors/cpp/cuda/translation.md:144`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across flavors/cpp/cuda/translation.md and flavors/cpp/kokkos/translation.md and flavors/fortran/openacc/translation-sibling.md and flavors/fortran/openmp/translation-sibling.md and references/verification-guide.md and transitions/fortran-to-cpp.md:
  "## Phase 4d: Verify Numerical Correctness" in flavors/cpp/cuda/translation.md (lines 400-404)
  vs "## Phase 4d: Verify Numerical Correctness" in flavors/cpp/kokkos/translation.md (lines 445-449)
  vs "## Phase 4d: Verify Numerical Correctness" in flavors/fortran/openacc/translation-sibling.md (lines 517-521)
  vs "## Phase 4d: Verify Numerical Correctness" in flavors/fortran/openmp/translation-sibling.md (lines 536-540)
  vs "#### One copy per port, at the source root" in references/verification-guide.md (lines 503-507)
  vs "#### Steps" in transitions/fortran-to-cpp.md (lines 255-259) (`flavors/cpp/cuda/translation.md:400`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across flavors/cpp/cuda/translation.md and flavors/cpp/kokkos/translation.md and flavors/fortran/openacc/translation-sibling.md and flavors/fortran/openmp/translation-sibling.md:
  "## Phase 4d: Verify Numerical Correctness" in flavors/cpp/cuda/translation.md (lines 416-426)
  vs "## Phase 4d: Verify Numerical Correctness" in flavors/cpp/kokkos/translation.md (lines 461-471)
  vs "## Phase 4d: Verify Numerical Correctness" in flavors/fortran/openacc/translation-sibling.md (lines 535-540)
  vs "## Phase 4d: Verify Numerical Correctness" in flavors/fortran/openmp/translation-sibling.md (lines 554-559) (`flavors/cpp/cuda/translation.md:416`)
- 91 additional finding(s) are available in the full evaluation artifacts.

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
