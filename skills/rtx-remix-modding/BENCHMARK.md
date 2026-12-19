# Skill Benchmark: rtx-remix-modding

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `rtx-remix-modding`
- Validation status: `passed`
- Evaluation date: 2026-12-18
- Evaluator version: `1.6.17`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 41 evaluation tasks (38 positive, 3 negative)
- Dataset digest: `sha256:fd9bb193c181dba2dfb11c736a2288ee70541a7cee193f6280496160eea4c870` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261218_224900_515_01acbc80b79b`
- Source digest: `sha256:0bccee48620d913f5999f62994e01656edd14044e03879fe4f7fc591258662e8` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| rtx-remix-modding | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | meta_analyzer | `openai/openai/gpt-6.1-sol` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `rtx-remix-modding`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 86.7% — baseline ran, but no comparable score was available; uplift unavailable | 86.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 98.8% → 100.0% (+1.2 points) | 92.7% → 97.6% (+4.9 points) |
| Correctness | 58.1% → 86.3% (+28.2 points) | 65.9% → 90.7% (+24.8 points) |
| Discoverability | 89.5% — baseline ran, but no comparable score was available; uplift unavailable | 92.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 32.0% → 60.6% (+28.6 points) | 34.2% → 56.2% (+22.0 points) |
| Efficiency | 97.2% — baseline ran, but no comparable score was available; uplift unavailable | 95.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.3% → 94.5% (-2.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.2% → 91.5% (-0.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,802,327 | 2,017,502 | +784,825 | +38.90% | skill 41/41; base 41/41 |
| claude-code | 1 | 55,903 | 74,437 | -18,534 | -24.90% | skill 1/1; base 1/1 |
| claude-code | 10 | 25,095 | 25,129 | -34 | -0.14% | skill 1/1; base 1/1 |
| claude-code | 11 | 55,695 | 124,235 | -68,540 | -55.17% | skill 1/1; base 1/1 |
| claude-code | 12 | 24,722 | 24,680 | +42 | +0.17% | skill 1/1; base 1/1 |
| claude-code | 13 | 56,625 | 24,537 | +32,088 | +130.77% | skill 1/1; base 1/1 |
| claude-code | 14 | 24,745 | 24,803 | -58 | -0.23% | skill 1/1; base 1/1 |
| claude-code | 15 | 124,946 | 25,863 | +99,083 | +383.11% | skill 1/1; base 1/1 |
| claude-code | 2 | 55,938 | 99,833 | -43,895 | -43.97% | skill 1/1; base 1/1 |
| claude-code | 24 | 130,360 | 25,220 | +105,140 | +416.89% | skill 1/1; base 1/1 |
| claude-code | 26 | 55,758 | 126,666 | -70,908 | -55.98% | skill 1/1; base 1/1 |
| claude-code | 29 | 90,779 | 25,231 | +65,548 | +259.79% | skill 1/1; base 1/1 |
| claude-code | 3 | 56,269 | 97,997 | -41,728 | -42.58% | skill 1/1; base 1/1 |
| claude-code | 30 | 93,605 | 25,273 | +68,332 | +270.38% | skill 1/1; base 1/1 |
| claude-code | 32 | 24,178 | 24,024 | +154 | +0.64% | skill 1/1; base 1/1 |
| claude-code | 34 | 55,710 | 73,535 | -17,825 | -24.24% | skill 1/1; base 1/1 |
| claude-code | 37 | 93,426 | 24,970 | +68,456 | +274.15% | skill 1/1; base 1/1 |
| claude-code | 39 | 121,991 | 24,765 | +97,226 | +392.59% | skill 1/1; base 1/1 |
| claude-code | 4 | 56,109 | 74,319 | -18,210 | -24.50% | skill 1/1; base 1/1 |
| claude-code | 40 | 130,927 | 25,710 | +105,217 | +409.25% | skill 1/1; base 1/1 |
| claude-code | 42 | 127,001 | 25,333 | +101,668 | +401.33% | skill 1/1; base 1/1 |
| claude-code | 44 | 162,695 | 100,111 | +62,584 | +62.51% | skill 1/1; base 1/1 |
| claude-code | 45 | 89,444 | 100,751 | -11,307 | -11.22% | skill 1/1; base 1/1 |
| claude-code | 46 | 56,957 | 24,678 | +32,279 | +130.80% | skill 1/1; base 1/1 |
| claude-code | 47 | 55,897 | 24,277 | +31,620 | +130.25% | skill 1/1; base 1/1 |
| claude-code | 5 | 55,876 | 98,549 | -42,673 | -43.30% | skill 1/1; base 1/1 |
| claude-code | 56 | 55,897 | 126,479 | -70,582 | -55.81% | skill 1/1; base 1/1 |
| claude-code | 58 | 55,998 | 74,798 | -18,800 | -25.13% | skill 1/1; base 1/1 |
| claude-code | 59 | 93,679 | 25,138 | +68,541 | +272.66% | skill 1/1; base 1/1 |
| claude-code | 6 | 55,952 | 24,066 | +31,886 | +132.49% | skill 1/1; base 1/1 |
| claude-code | 60 | 56,467 | 24,417 | +32,050 | +131.26% | skill 1/1; base 1/1 |
| claude-code | 61 | 24,569 | 24,346 | +223 | +0.92% | skill 1/1; base 1/1 |
| claude-code | 62 | 56,929 | 24,705 | +32,224 | +130.44% | skill 1/1; base 1/1 |
| claude-code | 63 | 57,139 | 25,329 | +31,810 | +125.59% | skill 1/1; base 1/1 |
| claude-code | 64 | 56,015 | 24,629 | +31,386 | +127.44% | skill 1/1; base 1/1 |
| claude-code | 65 | 56,923 | 24,846 | +32,077 | +129.10% | skill 1/1; base 1/1 |
| claude-code | 66 | 56,457 | 24,883 | +31,574 | +126.89% | skill 1/1; base 1/1 |
| claude-code | 67 | 56,252 | 24,577 | +31,675 | +128.88% | skill 1/1; base 1/1 |
| claude-code | 68 | 56,775 | 24,984 | +31,791 | +127.25% | skill 1/1; base 1/1 |
| claude-code | 7 | 56,939 | 74,086 | -17,147 | -23.14% | skill 1/1; base 1/1 |
| claude-code | 8 | 75,870 | 75,591 | +279 | +0.37% | skill 1/1; base 1/1 |
| claude-code | 9 | 49,815 | 49,702 | +113 | +0.23% | skill 1/1; base 1/1 |
| codex | All cases | 2,124,831 | 1,384,545 | +740,286 | +53.47% | skill 41/41; base 41/41 |
| codex | 1 | 29,659 | 40,775 | -11,116 | -27.26% | skill 1/1; base 1/1 |
| codex | 10 | 18,020 | 17,806 | +214 | +1.20% | skill 1/1; base 1/1 |
| codex | 11 | 29,597 | 123,546 | -93,949 | -76.04% | skill 1/1; base 1/1 |
| codex | 12 | 29,820 | 13,374 | +16,446 | +122.97% | skill 1/1; base 1/1 |
| codex | 13 | 63,428 | 13,371 | +50,057 | +374.37% | skill 1/1; base 1/1 |
| codex | 14 | 29,907 | 13,394 | +16,513 | +123.29% | skill 1/1; base 1/1 |
| codex | 15 | 49,148 | 38,746 | +10,402 | +26.85% | skill 1/1; base 1/1 |
| codex | 2 | 29,652 | 41,639 | -11,987 | -28.79% | skill 1/1; base 1/1 |
| codex | 24 | 49,251 | 17,737 | +31,514 | +177.67% | skill 1/1; base 1/1 |
| codex | 26 | 63,403 | 55,792 | +7,611 | +13.64% | skill 1/1; base 1/1 |
| codex | 29 | 66,015 | 16,817 | +49,198 | +292.55% | skill 1/1; base 1/1 |
| codex | 3 | 29,620 | 54,779 | -25,159 | -45.93% | skill 1/1; base 1/1 |
| codex | 30 | 66,005 | 13,958 | +52,047 | +372.88% | skill 1/1; base 1/1 |
| codex | 32 | 13,422 | 13,303 | +119 | +0.89% | skill 1/1; base 1/1 |
| codex | 34 | 29,678 | 55,289 | -25,611 | -46.32% | skill 1/1; base 1/1 |
| codex | 37 | 29,929 | 13,472 | +16,457 | +122.16% | skill 1/1; base 1/1 |
| codex | 39 | 82,442 | 21,806 | +60,636 | +278.07% | skill 1/1; base 1/1 |
| codex | 4 | 29,656 | 55,407 | -25,751 | -46.48% | skill 1/1; base 1/1 |
| codex | 40 | 108,363 | 24,665 | +83,698 | +339.34% | skill 1/1; base 1/1 |
| codex | 42 | 115,368 | 99,295 | +16,073 | +16.19% | skill 1/1; base 1/1 |
| codex | 44 | 71,024 | 13,943 | +57,081 | +409.39% | skill 1/1; base 1/1 |
| codex | 45 | 68,554 | 70,725 | -2,171 | -3.07% | skill 1/1; base 1/1 |
| codex | 46 | 85,770 | 13,626 | +72,144 | +529.46% | skill 1/1; base 1/1 |
| codex | 47 | 29,647 | 13,341 | +16,306 | +122.22% | skill 1/1; base 1/1 |
| codex | 5 | 29,609 | 54,773 | -25,164 | -45.94% | skill 1/1; base 1/1 |
| codex | 56 | 68,313 | 146,030 | -77,717 | -53.22% | skill 1/1; base 1/1 |
| codex | 58 | 29,696 | 27,180 | +2,516 | +9.26% | skill 1/1; base 1/1 |
| codex | 59 | 94,464 | 13,679 | +80,785 | +590.58% | skill 1/1; base 1/1 |
| codex | 6 | 29,624 | 13,431 | +16,193 | +120.56% | skill 1/1; base 1/1 |
| codex | 60 | 49,234 | 13,488 | +35,746 | +265.02% | skill 1/1; base 1/1 |
| codex | 61 | 29,686 | 13,329 | +16,357 | +122.72% | skill 1/1; base 1/1 |
| codex | 62 | 64,228 | 13,513 | +50,715 | +375.31% | skill 1/1; base 1/1 |
| codex | 63 | 47,560 | 17,509 | +30,051 | +171.63% | skill 1/1; base 1/1 |
| codex | 64 | 29,667 | 13,382 | +16,285 | +121.69% | skill 1/1; base 1/1 |
| codex | 65 | 63,793 | 13,892 | +49,901 | +359.21% | skill 1/1; base 1/1 |
| codex | 66 | 66,308 | 13,556 | +52,752 | +389.14% | skill 1/1; base 1/1 |
| codex | 67 | 69,650 | 13,487 | +56,163 | +416.42% | skill 1/1; base 1/1 |
| codex | 68 | 63,818 | 13,616 | +50,202 | +368.70% | skill 1/1; base 1/1 |
| codex | 7 | 48,091 | 40,982 | +7,109 | +17.35% | skill 1/1; base 1/1 |
| codex | 8 | 101,381 | 79,482 | +21,899 | +27.55% | skill 1/1; base 1/1 |
| codex | 9 | 22,331 | 26,610 | -4,279 | -16.08% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,927,158 | 3,402,047 | +1,525,111 | +44.83% | skill 82/82; base 82/82 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 19 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 41 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_efficiency: Large skill (5633 tokens, recommended max <5000). Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** QUALITY/quality_efficiency: Deeply nested references in code-mode.md (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** SECURITY/skillspector_execution_failure: skillspector scan did not execute reliably (agent-control analysis limitation): references/code-mode.md [static; obfuscated_instruction_text; analyzers=static_patterns_agent_snooping,static_patterns_anti_refusal,static_patterns_deserialization,static_patterns_excessive_agency,static_patterns_harmful_content,static_patterns_memory_poisoning,static_patterns_privilege_escalation,static_patterns_prompt_injection,static_patterns_rogue_agent,static_patterns_ssrf,static_patterns_supply_chain,static_patterns_system_prompt_leakage,static_patterns_tool_misuse]: Obfuscated instruction text could not be fully evaluated by the deterministic layer. (`.`)
- **MEDIUM** SECURITY/Incomplete referenced artifact analysis (AE1): analysis-evasion: references/code-mode.md (partial) (`SKILL.md:39`)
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
