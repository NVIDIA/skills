# Skill Benchmark: ai4m-vfx-sdk-run

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-vfx-sdk-run`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 18 evaluation tasks (12 positive, 6 negative)
- Dataset digest: `sha256:66c3bd081e36b849b79044df10061bed8d55bbe5b7611ce8493ff114aa016450` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_043856_3503_5a41f7bc3c09`
- Source digest: `sha256:331bfcbb8c10c7997e2e24b15ed3c96db7fd749893b07fd83ab4905999c3d79a` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-vfx-sdk-run | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-run | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-run | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-run | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-run | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-vfx-sdk-run`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 95.2% — baseline ran, but no comparable score was available; uplift unavailable | 91.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 88.9% → 100.0% (+11.1 points) | 55.6% → 97.2% (+41.6 points) |
| Correctness | 75.6% → 98.9% (+23.3 points) | 66.7% → 95.6% (+28.9 points) |
| Discoverability | 99.6% — baseline ran, but no comparable score was available; uplift unavailable | 85.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 58.9% → 98.6% (+39.7 points) | 60.3% → 87.2% (+26.9 points) |
| Efficiency | 78.8% — baseline ran, but no comparable score was available; uplift unavailable | 90.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 94.9% → 93.9% (-1.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.0% → 88.1% (+1.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,203,058 | 2,059,776 | +143,282 | +6.96% | skill 18/18; base 18/18 |
| claude-code | vfx-sdk-run-contextual-chain-plan-007 | 90,519 | 25,603 | +64,916 | +253.55% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-contextual-choose-app-008 | 121,277 | 98,987 | +22,290 | +22.52% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-contextual-credentials-010 | 118,424 | 75,328 | +43,096 | +57.21% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-contextual-docker-015 | 123,670 | 126,910 | -3,240 | -2.55% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-contextual-triton-009 | 122,798 | 125,626 | -2,828 | -2.25% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-explicit-demo-002 | 148,721 | 124,856 | +23,865 | +19.11% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-explicit-upscale-001 | 117,819 | 124,599 | -6,780 | -5.44% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-implicit-chain-003 | 126,292 | 127,951 | -1,659 | -1.30% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-implicit-overwrite-006 | 118,146 | 99,556 | +18,590 | +18.67% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-implicit-upscale-image-004 | 149,696 | 98,873 | +50,823 | +51.40% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-implicit-waiver-016 | 123,590 | 99,802 | +23,788 | +23.84% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-implicit-webcam-005 | 85,450 | 101,335 | -15,885 | -15.68% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-negative-audio-017 | 99,982 | 153,012 | -53,030 | -34.66% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-negative-dev-011 | 179,653 | 103,289 | +76,364 | +73.93% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-negative-ffmpeg-012 | 230,582 | 98,327 | +132,255 | +134.51% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-negative-install-014 | 25,485 | 25,781 | -296 | -1.15% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-negative-opencv-018 | 81,663 | 81,948 | -285 | -0.35% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-run-negative-troubleshoot-013 | 139,291 | 367,993 | -228,702 | -62.15% | skill 1/1; base 1/1 |
| codex | All cases | 2,089,020 | 2,239,354 | -150,334 | -6.71% | skill 18/18; base 18/18 |
| codex | vfx-sdk-run-contextual-chain-plan-007 | 14,115 | 14,142 | -27 | -0.19% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-contextual-choose-app-008 | 53,969 | 128,509 | -74,540 | -58.00% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-contextual-credentials-010 | 70,666 | 41,899 | +28,767 | +68.66% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-contextual-docker-015 | 69,413 | 97,111 | -27,698 | -28.52% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-contextual-triton-009 | 70,564 | 96,818 | -26,254 | -27.12% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-explicit-demo-002 | 74,486 | 146,225 | -71,739 | -49.06% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-explicit-upscale-001 | 95,744 | 119,338 | -23,594 | -19.77% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-implicit-chain-003 | 93,636 | 155,775 | -62,139 | -39.89% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-implicit-overwrite-006 | 71,011 | 187,241 | -116,230 | -62.08% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-implicit-upscale-image-004 | 95,340 | 92,375 | +2,965 | +3.21% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-implicit-waiver-016 | 95,463 | 112,419 | -16,956 | -15.08% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-implicit-webcam-005 | 29,804 | 46,253 | -16,449 | -35.56% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-negative-audio-017 | 86,864 | 308,082 | -221,218 | -71.80% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-negative-dev-011 | 590,506 | 329,284 | +261,222 | +79.33% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-negative-ffmpeg-012 | 99,962 | 145,469 | -45,507 | -31.28% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-negative-install-014 | 30,185 | 30,118 | +67 | +0.22% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-negative-opencv-018 | 382,644 | 88,023 | +294,621 | +334.71% | skill 1/1; base 1/1 |
| codex | vfx-sdk-run-negative-troubleshoot-013 | 64,648 | 100,273 | -35,625 | -35.53% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,292,078 | 4,299,130 | -7,052 | -0.16% | skill 36/36; base 36/36 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 2 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 18 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **LOW** QUALITY/quality_reliability: Inputs section does not distinguish required and optional values (`skills/ai4m-vfx-sdk-run/SKILL.md`)
- **LOW** SCHEMA/author_format: Author must be of the form 'Name <email@host>' (`skills/ai4m-vfx-sdk-run/SKILL.md`)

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
