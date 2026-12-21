# Skill Benchmark: aerial-sdk-troubleshooting

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `aerial-sdk-troubleshooting`
- Validation status: `passed`
- Evaluation date: 2026-11-25
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 15 evaluation tasks (11 positive, 4 negative)
- Dataset digest: `sha256:c7f7396aca4dd2522ebb09704e083b5d964b0d7dd66378a6e42c5683fd9fea8a` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| aerial-sdk-troubleshooting | nv_inference | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| aerial-sdk-troubleshooting | nv_inference | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| aerial-sdk-troubleshooting | nv_inference | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| aerial-sdk-troubleshooting | nv_inference | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| aerial-sdk-troubleshooting | nv_inference | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `aerial-sdk-troubleshooting`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 96.7% — baseline ran, but no comparable score was available; uplift unavailable | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 85.3% → 100.0% (+14.7 points) | 86.7% → 97.3% (+10.6 points) |
| Discoverability | 90.9% — baseline ran, but no comparable score was available; uplift unavailable | 89.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 72.8% → 99.2% (+26.4 points) | 72.8% → 91.5% (+18.7 points) |
| Efficiency | 93.6% — baseline ran, but no comparable score was available; uplift unavailable | 72.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 98.4% → 97.3% (-1.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.2% → 89.7% (+1.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,750,538 | 1,507,394 | +243,144 | +16.13% | skill 15/15; base 15/15 |
| claude-code | aerial-sdk-troubleshooting-001 | 110,393 | 36,039 | +74,354 | +206.32% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-002 | 187,227 | 107,086 | +80,141 | +74.84% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-003 | 113,367 | 107,289 | +6,078 | +5.67% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-004 | 110,751 | 142,529 | -31,778 | -22.30% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-005 | 113,378 | 108,220 | +5,158 | +4.77% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-006 | 147,855 | 106,347 | +41,508 | +39.03% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-007 | 112,720 | 147,549 | -34,829 | -23.61% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-008 | 35,710 | 35,474 | +236 | +0.67% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-009 | 153,961 | 107,195 | +46,766 | +43.63% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-010 | 154,746 | 107,996 | +46,750 | +43.29% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-011 | 113,076 | 35,713 | +77,363 | +216.62% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-neg-001 | 72,294 | 143,739 | -71,445 | -49.70% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-neg-002 | 144,799 | 180,087 | -35,288 | -19.59% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-neg-003 | 144,112 | 106,151 | +37,961 | +35.76% | skill 1/1; base 1/1 |
| claude-code | aerial-sdk-troubleshooting-neg-004 | 36,149 | 35,980 | +169 | +0.47% | skill 1/1; base 1/1 |
| codex | All cases | 763,926 | 754,857 | +9,069 | +1.20% | skill 15/15; base 15/15 |
| codex | aerial-sdk-troubleshooting-001 | 52,003 | 55,816 | -3,813 | -6.83% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-002 | 78,151 | 44,841 | +33,310 | +74.28% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-003 | 70,357 | 56,464 | +13,893 | +24.61% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-004 | 52,091 | 49,934 | +2,157 | +4.32% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-005 | 53,186 | 74,684 | -21,498 | -28.79% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-006 | 47,026 | 44,795 | +2,231 | +4.98% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-007 | 48,369 | 39,938 | +8,431 | +21.11% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-008 | 22,068 | 22,045 | +23 | +0.10% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-009 | 48,797 | 65,416 | -16,619 | -25.41% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-010 | 48,933 | 71,235 | -22,302 | -31.31% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-011 | 48,508 | 21,911 | +26,597 | +121.39% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-neg-001 | 49,909 | 86,489 | -36,580 | -42.29% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-neg-002 | 41,166 | 40,503 | +663 | +1.64% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-neg-003 | 81,132 | 62,818 | +18,314 | +29.15% | skill 1/1; base 1/1 |
| codex | aerial-sdk-troubleshooting-neg-004 | 22,230 | 17,968 | +4,262 | +23.72% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,514,464 | 2,262,251 | +252,213 | +11.15% | skill 30/30; base 30/30 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 22 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 15 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_efficiency: Instructions lack clear action verbs (`skills/aerial-sdk-troubleshooting/SKILL.md`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo -E (`references/deploy-container.md:27`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo  (`references/deploy-container.md:27`)
- **MEDIUM** SECURITY/Unrestricted Tool Access (EA1): Excessive Agency: run any command (`SKILL.md:30`)
- **MEDIUM** SECURITY/Sudo/Root Execution (PE2): Privilege Escalation: sudo -E (`SKILL.md:32`)
- 17 additional finding(s) are available in the full evaluation artifacts.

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
