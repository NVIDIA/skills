# Skill Benchmark: nemo-relay-install

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nemo-relay-install`
- Validation status: `passed`
- Evaluation date: 2026-12-01
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 15 evaluation tasks (14 positive, 1 negative)
- Dataset digest: `sha256:ac9a9cc622e67035055f7153d383fd5ea4ef6039a1dfb0eeb0bd7180f89dc9c1` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261201_205724_1156_6a61d195b899`
- Source digest: `sha256:3f1b8bdad6eb810550b368174b97db1462f128300ee3e4f7b080109fc1e5b66b` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nemo-relay-install | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nemo-relay-install | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nemo-relay-install | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nemo-relay-install | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nemo-relay-install | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nemo-relay-install`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 82.6% — baseline ran, but no comparable score was available; uplift unavailable | 80.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 93.3% → 76.7% (-16.6 points) | 93.3% → 76.7% (-16.6 points) |
| Correctness | 37.3% → 92.0% (+54.7 points) | 29.3% → 88.0% (+58.7 points) |
| Discoverability | 94.9% — baseline ran, but no comparable score was available; uplift unavailable | 91.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 31.6% → 73.2% (+41.6 points) | 29.6% → 68.2% (+38.6 points) |
| Efficiency | 76.2% — baseline ran, but no comparable score was available; uplift unavailable | 77.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 98.0% → 94.0% (-4.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.9% → 88.5% (-1.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 4,171,962 | 2,183,005 | +1,988,957 | +91.11% | skill 15/15; base 15/15 |
| claude-code | nemo-relay-install-001 | 235,978 | 337,488 | -101,510 | -30.08% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-002 | 190,361 | 143,158 | +47,203 | +32.97% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-003 | 233,819 | 106,659 | +127,160 | +119.22% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-004 | 477,937 | 143,493 | +334,444 | +233.07% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-005 | 452,291 | 107,337 | +344,954 | +321.37% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-006 | 147,643 | 303,839 | -156,196 | -51.41% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-007 | 109,710 | 106,528 | +3,182 | +2.99% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-008 | 187,934 | 35,665 | +152,269 | +426.94% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-009 | 195,762 | 108,432 | +87,330 | +80.54% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-010 | 155,255 | 146,173 | +9,082 | +6.21% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-011 | 317,659 | 106,922 | +210,737 | +197.09% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-012 | 581,633 | 107,449 | +474,184 | +441.31% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-013 | 187,212 | 142,802 | +44,410 | +31.10% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-014 | 320,607 | 143,481 | +177,126 | +123.45% | skill 1/1; base 1/1 |
| claude-code | nemo-relay-install-015 | 378,161 | 143,579 | +234,582 | +163.38% | skill 1/1; base 1/1 |
| codex | All cases | 1,709,856 | 1,233,210 | +476,646 | +38.65% | skill 15/15; base 15/15 |
| codex | nemo-relay-install-001 | 101,818 | 21,783 | +80,035 | +367.42% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-002 | 59,467 | 54,837 | +4,630 | +8.44% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-003 | 69,111 | 59,073 | +10,038 | +16.99% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-004 | 493,634 | 55,442 | +438,192 | +790.36% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-005 | 68,278 | 59,054 | +9,224 | +15.62% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-006 | 27,737 | 261,503 | -233,766 | -89.39% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-007 | 27,761 | 58,569 | -30,808 | -52.60% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-008 | 27,815 | 13,286 | +14,529 | +109.36% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-009 | 109,451 | 81,934 | +27,517 | +33.58% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-010 | 89,570 | 104,668 | -15,098 | -14.42% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-011 | 60,707 | 54,730 | +5,977 | +10.92% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-012 | 196,730 | 222,399 | -25,669 | -11.54% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-013 | 43,682 | 55,233 | -11,551 | -20.91% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-014 | 127,847 | 89,900 | +37,947 | +42.21% | skill 1/1; base 1/1 |
| codex | nemo-relay-install-015 | 206,248 | 40,799 | +165,449 | +405.52% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,881,818 | 3,416,215 | +2,465,603 | +72.17% | skill 30/30; base 30/30 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 12 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 15 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_correctness: Resource-based skill lacks documentation of available resources (`skills/nemo-relay-install/SKILL.md`)
- **MEDIUM** QUALITY/quality_correctness: SKILL_SPEC recommended field missing: 'metadata.tags' (`skills/nemo-relay-install/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Instructions' (`skills/nemo-relay-install/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/nemo-relay-install/SKILL.md`)
- **MEDIUM** SECURITY/External Transmission (E1): Data Exfiltration: https://api.github.com/ (`SKILL.md:45`)
- 7 additional finding(s) are available in the full evaluation artifacts.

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
