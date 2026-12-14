# Skill Benchmark: holoscan-app-lifecycle

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `holoscan-app-lifecycle`
- Validation status: `passed`
- Evaluation date: 2026-12-12
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 7 evaluation tasks (4 positive, 3 negative)
- Dataset digest: `sha256:5cc979ad7d3ebb3fdb13eca016e0a54c4a51d8843d43daaf0336b4bf99a2804b` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261212_015616_296_fe7f61ec38c9`
- Source digest: `sha256:0759f37c25fe81bf0fbf3f3198e0e41d456465a78fa71e7d793e4367c0dd056b` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| holoscan-app-lifecycle | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-app-lifecycle | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-app-lifecycle | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-app-lifecycle | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| holoscan-app-lifecycle | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `holoscan-app-lifecycle`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 92.4% — baseline ran, but no comparable score was available; uplift unavailable | Not available |
| Security | 100.0% → 100.0% (±0.0 points) | Not available |
| Correctness | 45.7% → 97.1% (+51.4 points) | Not available |
| Discoverability | 100.0% — baseline ran, but no comparable score was available; uplift unavailable | Not available |
| Effectiveness | 24.3% → 73.5% (+49.2 points) | Not available |
| Efficiency | 91.5% — baseline ran, but no comparable score was available; uplift unavailable | Not available |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.4% → 92.8% (-3.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 906,134 | 601,078 | +305,056 | +50.75% | skill 7/7; base 7/7 |
| claude-code | holoscan-app-lifecycle-004 | 24,643 | 24,818 | -175 | -0.71% | skill 1/1; base 1/1 |
| claude-code | holoscan-app-lifecycle-006 | 24,614 | 49,690 | -25,076 | -50.46% | skill 1/1; base 1/1 |
| claude-code | holoscan-app-lifecycle-007 | 160,139 | 74,364 | +85,775 | +115.34% | skill 1/1; base 1/1 |
| claude-code | holoscan-app-lifecycle-011 | 198,112 | 75,782 | +122,330 | +161.42% | skill 1/1; base 1/1 |
| claude-code | holoscan-app-lifecycle-013 | 212,465 | 100,879 | +111,586 | +110.61% | skill 1/1; base 1/1 |
| claude-code | holoscan-app-lifecycle-014 | 261,779 | 225,819 | +35,960 | +15.92% | skill 1/1; base 1/1 |
| claude-code | holoscan-app-lifecycle-015 | 24,382 | 49,726 | -25,344 | -50.97% | skill 1/1; base 1/1 |
| codex | All cases | 591,073 | 484,074 | +106,999 | +22.10% | skill 7/7; base 7/7 |
| codex | holoscan-app-lifecycle-004 | 13,612 | 13,478 | +134 | +0.99% | skill 1/1; base 1/1 |
| codex | holoscan-app-lifecycle-006 | 13,747 | 31,886 | -18,139 | -56.89% | skill 1/1; base 1/1 |
| codex | holoscan-app-lifecycle-007 | 130,804 | 256,055 | -125,251 | -48.92% | skill 1/1; base 1/1 |
| codex | holoscan-app-lifecycle-011 | 145,251 | 55,510 | +89,741 | +161.67% | skill 1/1; base 1/1 |
| codex | holoscan-app-lifecycle-013 | 97,580 | 56,211 | +41,369 | +73.60% | skill 1/1; base 1/1 |
| codex | holoscan-app-lifecycle-014 | 176,648 | 57,351 | +119,297 | +208.01% | skill 1/1; base 1/1 |
| codex | holoscan-app-lifecycle-015 | 13,431 | 13,583 | -152 | -1.12% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,497,207 | 1,085,152 | +412,055 | +37.97% | skill 14/14; base 14/14 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED** | 11 validator(s); 0 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 7 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- Schema & Repository Governance: Found skill manifest: SKILL.md
- Semantic Version Validation: No semantic version label present; resource will use commit-hash history (opting back out of an existing label is allowed)
- Security Scan: No security vulnerabilities detected (secrets, API keys, credentials)
- PII Scan: Scanning 5 files for PII
- Code Integrity & Hygiene: Checking 5 markdown files for dead links
- Unicode Smuggling Detection: No invisible Unicode characters detected in 5 file(s)
- QUALITY: Score: 100.0/100 (Grade: A)
- SCRIPT_LINT: No scripts/ directory found
- Context Deduplication: Collected 5 file(s)
- Inter-Skill Deduplication: Parsed skill 'holoscan-app-lifecycle': 199 char description
- AGENT_EVAL: Tier 3 evaluation complete: verdict PASS; best agent claude-code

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
