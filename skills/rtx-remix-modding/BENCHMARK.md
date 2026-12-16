# Skill Benchmark: rtx-remix-modding

> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

## Evaluation Metadata

- Skill: `rtx-remix-modding`
- Validation status: `failed`
- Evaluation date: 2026-12-15
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 49 evaluation tasks (46 positive, 3 negative)
- Dataset digest: `sha256:db7e676634d9de7e99f5263401080f92d76ea2f2eac5cf8e99509458a2011ccb` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| rtx-remix-modding | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| rtx-remix-modding | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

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
| Overall | 82.5% — baseline ran, but no comparable score was available; uplift unavailable | 82.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 99.0% (-1.0 points) | 89.8% → 100.0% (+10.2 points) |
| Correctness | 40.0% → 82.9% (+42.9 points) | 26.5% → 74.3% (+47.8 points) |
| Discoverability | 87.8% — baseline ran, but no comparable score was available; uplift unavailable | 94.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 31.4% → 45.7% (+14.3 points) | 27.3% → 45.2% (+17.9 points) |
| Efficiency | 97.2% — baseline ran, but no comparable score was available; uplift unavailable | 96.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.5% → 95.0% (-2.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.8% → 92.0% (-0.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,165,071 | 3,296,452 | -131,381 | -3.99% | skill 49/49; base 49/49 |
| claude-code | 1 | 55,405 | 125,287 | -69,882 | -55.78% | skill 1/1; base 1/1 |
| claude-code | 10 | 25,016 | 25,015 | +1 | +0.00% | skill 1/1; base 1/1 |
| claude-code | 11 | 55,004 | 124,982 | -69,978 | -55.99% | skill 1/1; base 1/1 |
| claude-code | 12 | 24,643 | 24,536 | +107 | +0.44% | skill 1/1; base 1/1 |
| claude-code | 13 | 24,704 | 24,513 | +191 | +0.78% | skill 1/1; base 1/1 |
| claude-code | 14 | 24,845 | 24,758 | +87 | +0.35% | skill 1/1; base 1/1 |
| claude-code | 15 | 195,717 | 25,561 | +170,156 | +665.69% | skill 1/1; base 1/1 |
| claude-code | 16 | 156,167 | 100,264 | +55,903 | +55.76% | skill 1/1; base 1/1 |
| claude-code | 17 | 55,676 | 74,041 | -18,365 | -24.80% | skill 1/1; base 1/1 |
| claude-code | 18 | 49,270 | 49,068 | +202 | +0.41% | skill 1/1; base 1/1 |
| claude-code | 19 | 55,240 | 73,780 | -18,540 | -25.13% | skill 1/1; base 1/1 |
| claude-code | 2 | 55,377 | 99,679 | -44,302 | -44.44% | skill 1/1; base 1/1 |
| claude-code | 20 | 135,980 | 125,329 | +10,651 | +8.50% | skill 1/1; base 1/1 |
| claude-code | 21 | 55,352 | 125,089 | -69,737 | -55.75% | skill 1/1; base 1/1 |
| claude-code | 22 | 55,660 | 127,088 | -71,428 | -56.20% | skill 1/1; base 1/1 |
| claude-code | 23 | 80,658 | 73,070 | +7,588 | +10.38% | skill 1/1; base 1/1 |
| claude-code | 24 | 55,250 | 72,563 | -17,313 | -23.86% | skill 1/1; base 1/1 |
| claude-code | 25 | 55,300 | 124,477 | -69,177 | -55.57% | skill 1/1; base 1/1 |
| claude-code | 26 | 55,331 | 98,264 | -42,933 | -43.69% | skill 1/1; base 1/1 |
| claude-code | 27 | 55,342 | 122,465 | -67,123 | -54.81% | skill 1/1; base 1/1 |
| claude-code | 28 | 55,232 | 73,500 | -18,268 | -24.85% | skill 1/1; base 1/1 |
| claude-code | 29 | 56,352 | 24,760 | +31,592 | +127.59% | skill 1/1; base 1/1 |
| claude-code | 3 | 55,586 | 98,391 | -42,805 | -43.50% | skill 1/1; base 1/1 |
| claude-code | 30 | 55,975 | 24,476 | +31,499 | +128.69% | skill 1/1; base 1/1 |
| claude-code | 31 | 55,839 | 49,470 | +6,369 | +12.87% | skill 1/1; base 1/1 |
| claude-code | 32 | 24,179 | 24,009 | +170 | +0.71% | skill 1/1; base 1/1 |
| claude-code | 33 | 55,115 | 73,569 | -18,454 | -25.08% | skill 1/1; base 1/1 |
| claude-code | 34 | 55,168 | 98,493 | -43,325 | -43.99% | skill 1/1; base 1/1 |
| claude-code | 35 | 55,389 | 74,245 | -18,856 | -25.40% | skill 1/1; base 1/1 |
| claude-code | 36 | 56,058 | 24,758 | +31,300 | +126.42% | skill 1/1; base 1/1 |
| claude-code | 37 | 89,853 | 24,864 | +64,989 | +261.38% | skill 1/1; base 1/1 |
| claude-code | 38 | 90,963 | 24,999 | +65,964 | +263.87% | skill 1/1; base 1/1 |
| claude-code | 39 | 56,328 | 24,656 | +31,672 | +128.46% | skill 1/1; base 1/1 |
| claude-code | 4 | 55,586 | 74,085 | -18,499 | -24.97% | skill 1/1; base 1/1 |
| claude-code | 40 | 56,001 | 25,394 | +30,607 | +120.53% | skill 1/1; base 1/1 |
| claude-code | 41 | 55,394 | 74,324 | -18,930 | -25.47% | skill 1/1; base 1/1 |
| claude-code | 42 | 55,471 | 74,100 | -18,629 | -25.14% | skill 1/1; base 1/1 |
| claude-code | 44 | 160,846 | 25,354 | +135,492 | +534.40% | skill 1/1; base 1/1 |
| claude-code | 45 | 154,318 | 125,562 | +28,756 | +22.90% | skill 1/1; base 1/1 |
| claude-code | 46 | 55,771 | 24,713 | +31,058 | +125.67% | skill 1/1; base 1/1 |
| claude-code | 47 | 55,387 | 24,386 | +31,001 | +127.13% | skill 1/1; base 1/1 |
| claude-code | 5 | 55,364 | 98,119 | -42,755 | -43.57% | skill 1/1; base 1/1 |
| claude-code | 55 | 55,352 | 73,753 | -18,401 | -24.95% | skill 1/1; base 1/1 |
| claude-code | 56 | 55,283 | 99,134 | -43,851 | -44.23% | skill 1/1; base 1/1 |
| claude-code | 58 | 55,412 | 74,026 | -18,614 | -25.15% | skill 1/1; base 1/1 |
| claude-code | 6 | 24,363 | 24,142 | +221 | +0.92% | skill 1/1; base 1/1 |
| claude-code | 7 | 56,583 | 73,834 | -17,251 | -23.36% | skill 1/1; base 1/1 |
| claude-code | 8 | 76,213 | 75,619 | +594 | +0.79% | skill 1/1; base 1/1 |
| claude-code | 9 | 49,753 | 49,888 | -135 | -0.27% | skill 1/1; base 1/1 |
| codex | All cases | 1,880,084 | 1,983,941 | -103,857 | -5.23% | skill 49/49; base 49/49 |
| codex | 1 | 29,619 | 56,302 | -26,683 | -47.39% | skill 1/1; base 1/1 |
| codex | 10 | 17,937 | 21,951 | -4,014 | -18.29% | skill 1/1; base 1/1 |
| codex | 11 | 29,593 | 88,357 | -58,764 | -66.51% | skill 1/1; base 1/1 |
| codex | 12 | 29,809 | 13,367 | +16,442 | +123.00% | skill 1/1; base 1/1 |
| codex | 13 | 64,709 | 13,362 | +51,347 | +384.28% | skill 1/1; base 1/1 |
| codex | 14 | 29,762 | 13,449 | +16,313 | +121.30% | skill 1/1; base 1/1 |
| codex | 15 | 49,083 | 22,663 | +26,420 | +116.58% | skill 1/1; base 1/1 |
| codex | 16 | 48,795 | 59,213 | -10,418 | -17.59% | skill 1/1; base 1/1 |
| codex | 17 | 48,788 | 41,029 | +7,759 | +18.91% | skill 1/1; base 1/1 |
| codex | 18 | 29,715 | 27,296 | +2,419 | +8.86% | skill 1/1; base 1/1 |
| codex | 19 | 29,601 | 41,435 | -11,834 | -28.56% | skill 1/1; base 1/1 |
| codex | 2 | 29,645 | 41,574 | -11,929 | -28.69% | skill 1/1; base 1/1 |
| codex | 20 | 48,851 | 90,444 | -41,593 | -45.99% | skill 1/1; base 1/1 |
| codex | 21 | 29,626 | 54,707 | -25,081 | -45.85% | skill 1/1; base 1/1 |
| codex | 22 | 29,650 | 72,015 | -42,365 | -58.83% | skill 1/1; base 1/1 |
| codex | 23 | 43,833 | 40,952 | +2,881 | +7.04% | skill 1/1; base 1/1 |
| codex | 24 | 29,596 | 41,498 | -11,902 | -28.68% | skill 1/1; base 1/1 |
| codex | 25 | 29,645 | 56,404 | -26,759 | -47.44% | skill 1/1; base 1/1 |
| codex | 26 | 63,059 | 56,049 | +7,010 | +12.51% | skill 1/1; base 1/1 |
| codex | 27 | 29,597 | 40,813 | -11,216 | -27.48% | skill 1/1; base 1/1 |
| codex | 28 | 29,638 | 41,053 | -11,415 | -27.81% | skill 1/1; base 1/1 |
| codex | 29 | 29,926 | 13,510 | +16,416 | +121.51% | skill 1/1; base 1/1 |
| codex | 3 | 29,598 | 54,980 | -25,382 | -46.17% | skill 1/1; base 1/1 |
| codex | 30 | 29,784 | 13,462 | +16,322 | +121.24% | skill 1/1; base 1/1 |
| codex | 31 | 29,820 | 41,171 | -11,351 | -27.57% | skill 1/1; base 1/1 |
| codex | 32 | 29,747 | 13,310 | +16,437 | +123.49% | skill 1/1; base 1/1 |
| codex | 33 | 29,605 | 40,793 | -11,188 | -27.43% | skill 1/1; base 1/1 |
| codex | 34 | 29,641 | 41,714 | -12,073 | -28.94% | skill 1/1; base 1/1 |
| codex | 35 | 29,600 | 56,018 | -26,418 | -47.16% | skill 1/1; base 1/1 |
| codex | 36 | 46,416 | 13,584 | +32,832 | +241.70% | skill 1/1; base 1/1 |
| codex | 37 | 29,845 | 13,565 | +16,280 | +120.01% | skill 1/1; base 1/1 |
| codex | 38 | 70,174 | 26,058 | +44,116 | +169.30% | skill 1/1; base 1/1 |
| codex | 39 | 86,045 | 13,437 | +72,608 | +540.36% | skill 1/1; base 1/1 |
| codex | 4 | 29,671 | 41,454 | -11,783 | -28.42% | skill 1/1; base 1/1 |
| codex | 40 | 47,948 | 63,523 | -15,575 | -24.52% | skill 1/1; base 1/1 |
| codex | 41 | 29,766 | 57,758 | -27,992 | -48.46% | skill 1/1; base 1/1 |
| codex | 42 | 29,761 | 57,155 | -27,394 | -47.93% | skill 1/1; base 1/1 |
| codex | 44 | 88,839 | 14,058 | +74,781 | +531.95% | skill 1/1; base 1/1 |
| codex | 45 | 48,975 | 75,990 | -27,015 | -35.55% | skill 1/1; base 1/1 |
| codex | 46 | 87,143 | 13,528 | +73,615 | +544.17% | skill 1/1; base 1/1 |
| codex | 47 | 29,659 | 13,337 | +16,322 | +122.38% | skill 1/1; base 1/1 |
| codex | 5 | 29,574 | 54,830 | -25,256 | -46.06% | skill 1/1; base 1/1 |
| codex | 55 | 29,587 | 41,734 | -12,147 | -29.11% | skill 1/1; base 1/1 |
| codex | 56 | 29,662 | 121,373 | -91,711 | -75.56% | skill 1/1; base 1/1 |
| codex | 58 | 29,651 | 27,275 | +2,376 | +8.71% | skill 1/1; base 1/1 |
| codex | 6 | 29,608 | 13,365 | +16,243 | +121.53% | skill 1/1; base 1/1 |
| codex | 7 | 29,689 | 40,693 | -11,004 | -27.04% | skill 1/1; base 1/1 |
| codex | 8 | 47,303 | 49,886 | -2,583 | -5.18% | skill 1/1; base 1/1 |
| codex | 9 | 22,496 | 22,447 | +49 | +0.22% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,045,155 | 5,280,393 | -235,238 | -4.45% | skill 98/98; base 98/98 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 12 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **FAILED** | 1 validator(s); 0 finding(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/code-mode.md and references/tool-mode.md:
  "### Import a file" in references/code-mode.md (lines 128-161)
  vs "## `import_asset`" in references/tool-mode.md (lines 14-42) (`references/code-mode.md:128`)
- **MEDIUM** QUALITY/quality_efficiency: Large skill (5170 tokens, recommended max <5000). Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** QUALITY/quality_efficiency: Deeply nested references in code-mode.md (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without
  asking (`SKILL.md:150`)
- 8 additional finding(s) are available in the full evaluation artifacts.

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
