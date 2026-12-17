# Skill Benchmark: omniverse-cad-to-simready

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `omniverse-cad-to-simready`
- Validation status: `passed`
- Evaluation date: 2026-12-17
- Evaluator version: `1.6.16`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 8 evaluation tasks (7 positive, 1 negative)
- Dataset digest: `sha256:eeaff335fc23f984591fcff27f42fd5f981ae74c61eb62c22b9c2f155e39afd7` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261217_161522_287_22c36e48b766`
- Source digest: `sha256:5061f0e6045fca76bc26afd5b48de722c2a4d803dbdd2b9a47fa8096cd1f57ed` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| omniverse-cad-to-simready | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| omniverse-cad-to-simready | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| omniverse-cad-to-simready | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| omniverse-cad-to-simready | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| omniverse-cad-to-simready | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `omniverse-cad-to-simready`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 90.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 81.3% → 100.0% (+18.7 points) |
| Correctness | 72.5% → 100.0% (+27.5 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 42.9% → 82.7% (+39.8 points) |
| Efficiency | 90.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.3% → 87.1% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 1,416,474 | 782,914 | +633,560 | +80.92% | skill 8/8; base 8/8 |
| codex | cad-to-simready-agentic-final-render | 162,266 | 57,973 | +104,293 | +179.90% | skill 1/1; base 1/1 |
| codex | cad-to-simready-agentic-no-composed-workflow | 119,651 | 154,745 | -35,094 | -22.68% | skill 1/1; base 1/1 |
| codex | cad-to-simready-agentic-no-service-key | 214,179 | 102,154 | +112,025 | +109.66% | skill 1/1; base 1/1 |
| codex | cad-to-simready-agentic-texture | 162,985 | 60,783 | +102,202 | +168.14% | skill 1/1; base 1/1 |
| codex | cad-to-simready-content-agents-blocked | 187,368 | 64,408 | +122,960 | +190.91% | skill 1/1; base 1/1 |
| codex | cad-to-simready-conversion-only-positive | 349,561 | 90,623 | +258,938 | +285.73% | skill 1/1; base 1/1 |
| codex | cad-to-simready-end-to-end-positive | 200,257 | 223,764 | -23,507 | -10.51% | skill 1/1; base 1/1 |
| codex | cad-to-simready-viewer-distractor-negative | 20,207 | 28,464 | -8,257 | -29.01% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,416,474 | 782,914 | +633,560 | +80.92% | skill 8/8; base 8/8 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 214 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 12 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 8 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/simready-conform-profile/references/FET_000_CORE/README.md and references/simready-conform-profile/references/FET_001_MINIMAL/README.md and references/simready-conform-profile/references/FET_004_SIMULATE_MULTI_BODY_PHYSICS/README.md and references/simready-conform-profile/references/FET_005_SIMULATE_GRASP_PHYSICS/README.md:
  "## Upstream Skill" in references/simready-conform-profile/references/FET_000_CORE/README.md (lines 3-18)
  vs "## Upstream Skill" in references/simready-conform-profile/references/FET_001_MINIMAL/README.md (lines 3-18)
  vs "## Upstream Skill" in references/simready-conform-profile/references/FET_004_SIMULATE_MULTI_BODY_PHYSICS/README.md (lines 3-18)
  vs "## Upstream Skill" in references/simready-conform-profile/references/FET_005_SIMULATE_GRASP_PHYSICS/README.md (lines 3-19) (`references/simready-conform-profile/references/FET_000_CORE/README.md:3`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/omni-asset-validate-geometry/README.md and references/omni-asset-validate-physics/README.md and references/omni-asset-validate/README.md and references/simready-validate/README.md and references/validate-usd-minimum/README.md:
  "## Output Format" in references/omni-asset-validate-geometry/README.md (lines 56-83)
  vs "## Output Format" in references/omni-asset-validate-physics/README.md (lines 56-83)
  vs "## Output Format" in references/omni-asset-validate/README.md (lines 69-88)
  vs "## Output Format" in references/simready-validate/README.md (lines 118-152)
  vs "## Report Contract" in references/validate-usd-minimum/README.md (lines 54-73) (`references/omni-asset-validate-geometry/README.md:56`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/content-agents/references/content-workflow-physics/README.md and references/recovery-0.3.md:
  "## Physics execution" in references/content-agents/references/content-workflow-physics/README.md (lines 33-41)
  vs "### 4. Check and run Physics" in references/recovery-0.3.md (lines 215-223) (`references/content-agents/references/content-workflow-physics/README.md:33`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/nv-core-package-sample-validation/README.md and references/nv-core-package-sample/README.md:
  "## Output Format" in references/nv-core-package-sample-validation/README.md (lines 69-87)
  vs "## Output Format" in references/nv-core-package-sample/README.md (lines 108-127) (`references/nv-core-package-sample-validation/README.md:69`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/nv-core-package-sample-validation/README.md and references/nv-core-package-sample/README.md:
  "## Upstream Reference" in references/nv-core-package-sample-validation/README.md (lines 14-25)
  vs "## Upstream Reference" in references/nv-core-package-sample/README.md (lines 26-37) (`references/nv-core-package-sample-validation/README.md:14`)
- 221 additional finding(s) are available in the full evaluation artifacts.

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
