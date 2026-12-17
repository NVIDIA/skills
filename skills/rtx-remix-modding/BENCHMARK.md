# Skill Benchmark: rtx-remix-modding

> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

## Evaluation Metadata

- Skill: `rtx-remix-modding`
- Validation status: `failed`
- Evaluation date: 2026-12-17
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
| Overall | 83.7% — baseline ran, but no comparable score was available; uplift unavailable | 81.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 99.0% → 100.0% (+1.0 points) | 89.8% → 100.0% (+10.2 points) |
| Correctness | 41.6% → 81.6% (+40.0 points) | 26.5% → 73.9% (+47.4 points) |
| Discoverability | 92.1% — baseline ran, but no comparable score was available; uplift unavailable | 90.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 32.2% → 47.5% (+15.3 points) | 29.3% → 44.7% (+15.4 points) |
| Efficiency | 97.1% — baseline ran, but no comparable score was available; uplift unavailable | 96.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.5% → 94.8% (-2.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.9% → 92.0% (-0.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,230,554 | 3,350,778 | -120,224 | -3.59% | skill 49/49; base 49/49 |
| claude-code | 1 | 55,424 | 100,142 | -44,718 | -44.65% | skill 1/1; base 1/1 |
| claude-code | 10 | 24,796 | 25,027 | -231 | -0.92% | skill 1/1; base 1/1 |
| claude-code | 11 | 55,315 | 150,178 | -94,863 | -63.17% | skill 1/1; base 1/1 |
| claude-code | 12 | 24,841 | 24,621 | +220 | +0.89% | skill 1/1; base 1/1 |
| claude-code | 13 | 56,180 | 24,631 | +31,549 | +128.09% | skill 1/1; base 1/1 |
| claude-code | 14 | 24,666 | 24,644 | +22 | +0.09% | skill 1/1; base 1/1 |
| claude-code | 15 | 197,365 | 25,445 | +171,920 | +675.65% | skill 1/1; base 1/1 |
| claude-code | 16 | 156,478 | 99,257 | +57,221 | +57.65% | skill 1/1; base 1/1 |
| claude-code | 17 | 55,719 | 73,825 | -18,106 | -24.53% | skill 1/1; base 1/1 |
| claude-code | 18 | 49,264 | 74,105 | -24,841 | -33.52% | skill 1/1; base 1/1 |
| claude-code | 19 | 55,346 | 100,111 | -44,765 | -44.72% | skill 1/1; base 1/1 |
| claude-code | 2 | 55,462 | 125,915 | -70,453 | -55.95% | skill 1/1; base 1/1 |
| claude-code | 20 | 170,389 | 150,887 | +19,502 | +12.92% | skill 1/1; base 1/1 |
| claude-code | 21 | 55,483 | 74,132 | -18,649 | -25.16% | skill 1/1; base 1/1 |
| claude-code | 22 | 55,627 | 100,814 | -45,187 | -44.82% | skill 1/1; base 1/1 |
| claude-code | 23 | 80,609 | 73,177 | +7,432 | +10.16% | skill 1/1; base 1/1 |
| claude-code | 24 | 55,311 | 98,181 | -42,870 | -43.66% | skill 1/1; base 1/1 |
| claude-code | 25 | 55,235 | 99,057 | -43,822 | -44.24% | skill 1/1; base 1/1 |
| claude-code | 26 | 55,341 | 98,623 | -43,282 | -43.89% | skill 1/1; base 1/1 |
| claude-code | 27 | 55,392 | 73,349 | -17,957 | -24.48% | skill 1/1; base 1/1 |
| claude-code | 28 | 55,353 | 73,136 | -17,783 | -24.31% | skill 1/1; base 1/1 |
| claude-code | 29 | 56,341 | 24,658 | +31,683 | +128.49% | skill 1/1; base 1/1 |
| claude-code | 3 | 55,713 | 123,501 | -67,788 | -54.89% | skill 1/1; base 1/1 |
| claude-code | 30 | 55,601 | 74,121 | -18,520 | -24.99% | skill 1/1; base 1/1 |
| claude-code | 31 | 56,138 | 24,712 | +31,426 | +127.17% | skill 1/1; base 1/1 |
| claude-code | 32 | 24,150 | 23,981 | +169 | +0.70% | skill 1/1; base 1/1 |
| claude-code | 33 | 55,370 | 48,862 | +6,508 | +13.32% | skill 1/1; base 1/1 |
| claude-code | 34 | 55,342 | 98,590 | -43,248 | -43.87% | skill 1/1; base 1/1 |
| claude-code | 35 | 55,474 | 100,917 | -45,443 | -45.03% | skill 1/1; base 1/1 |
| claude-code | 36 | 56,076 | 24,578 | +31,498 | +128.16% | skill 1/1; base 1/1 |
| claude-code | 37 | 89,454 | 24,837 | +64,617 | +260.16% | skill 1/1; base 1/1 |
| claude-code | 38 | 56,409 | 24,964 | +31,445 | +125.96% | skill 1/1; base 1/1 |
| claude-code | 39 | 56,362 | 24,528 | +31,834 | +129.79% | skill 1/1; base 1/1 |
| claude-code | 4 | 55,735 | 74,178 | -18,443 | -24.86% | skill 1/1; base 1/1 |
| claude-code | 40 | 55,915 | 25,043 | +30,872 | +123.28% | skill 1/1; base 1/1 |
| claude-code | 41 | 55,508 | 74,232 | -18,724 | -25.22% | skill 1/1; base 1/1 |
| claude-code | 42 | 55,939 | 74,588 | -18,649 | -25.00% | skill 1/1; base 1/1 |
| claude-code | 44 | 158,751 | 25,289 | +133,462 | +527.75% | skill 1/1; base 1/1 |
| claude-code | 45 | 154,605 | 151,764 | +2,841 | +1.87% | skill 1/1; base 1/1 |
| claude-code | 46 | 56,153 | 24,734 | +31,419 | +127.03% | skill 1/1; base 1/1 |
| claude-code | 47 | 55,404 | 24,407 | +30,997 | +127.00% | skill 1/1; base 1/1 |
| claude-code | 5 | 55,377 | 73,137 | -17,760 | -24.28% | skill 1/1; base 1/1 |
| claude-code | 55 | 55,335 | 73,545 | -18,210 | -24.76% | skill 1/1; base 1/1 |
| claude-code | 56 | 55,545 | 124,215 | -68,670 | -55.28% | skill 1/1; base 1/1 |
| claude-code | 58 | 55,467 | 74,103 | -18,636 | -25.15% | skill 1/1; base 1/1 |
| claude-code | 6 | 55,330 | 24,172 | +31,158 | +128.90% | skill 1/1; base 1/1 |
| claude-code | 7 | 56,505 | 73,925 | -17,420 | -23.56% | skill 1/1; base 1/1 |
| claude-code | 8 | 76,554 | 75,980 | +574 | +0.76% | skill 1/1; base 1/1 |
| claude-code | 9 | 50,405 | 49,960 | +445 | +0.89% | skill 1/1; base 1/1 |
| codex | All cases | 1,817,570 | 1,998,186 | -180,616 | -9.04% | skill 49/49; base 49/49 |
| codex | 1 | 29,625 | 41,011 | -11,386 | -27.76% | skill 1/1; base 1/1 |
| codex | 10 | 17,841 | 17,946 | -105 | -0.59% | skill 1/1; base 1/1 |
| codex | 11 | 29,602 | 176,703 | -147,101 | -83.25% | skill 1/1; base 1/1 |
| codex | 12 | 29,787 | 13,427 | +16,360 | +121.84% | skill 1/1; base 1/1 |
| codex | 13 | 114,487 | 13,374 | +101,113 | +756.04% | skill 1/1; base 1/1 |
| codex | 14 | 13,525 | 13,459 | +66 | +0.49% | skill 1/1; base 1/1 |
| codex | 15 | 49,246 | 22,549 | +26,697 | +118.40% | skill 1/1; base 1/1 |
| codex | 16 | 29,660 | 41,481 | -11,821 | -28.50% | skill 1/1; base 1/1 |
| codex | 17 | 48,885 | 41,021 | +7,864 | +19.17% | skill 1/1; base 1/1 |
| codex | 18 | 29,738 | 27,107 | +2,631 | +9.71% | skill 1/1; base 1/1 |
| codex | 19 | 29,622 | 41,434 | -11,812 | -28.51% | skill 1/1; base 1/1 |
| codex | 2 | 29,616 | 41,132 | -11,516 | -28.00% | skill 1/1; base 1/1 |
| codex | 20 | 48,882 | 73,264 | -24,382 | -33.28% | skill 1/1; base 1/1 |
| codex | 21 | 29,643 | 40,998 | -11,355 | -27.70% | skill 1/1; base 1/1 |
| codex | 22 | 29,662 | 73,457 | -43,795 | -59.62% | skill 1/1; base 1/1 |
| codex | 23 | 29,585 | 54,093 | -24,508 | -45.31% | skill 1/1; base 1/1 |
| codex | 24 | 29,628 | 56,455 | -26,827 | -47.52% | skill 1/1; base 1/1 |
| codex | 25 | 29,654 | 41,626 | -11,972 | -28.76% | skill 1/1; base 1/1 |
| codex | 26 | 48,318 | 57,068 | -8,750 | -15.33% | skill 1/1; base 1/1 |
| codex | 27 | 29,591 | 55,264 | -25,673 | -46.46% | skill 1/1; base 1/1 |
| codex | 28 | 29,595 | 40,942 | -11,347 | -27.71% | skill 1/1; base 1/1 |
| codex | 29 | 29,919 | 13,537 | +16,382 | +121.02% | skill 1/1; base 1/1 |
| codex | 3 | 29,611 | 72,033 | -42,422 | -58.89% | skill 1/1; base 1/1 |
| codex | 30 | 29,784 | 41,016 | -11,232 | -27.38% | skill 1/1; base 1/1 |
| codex | 31 | 29,847 | 55,773 | -25,926 | -46.48% | skill 1/1; base 1/1 |
| codex | 32 | 13,460 | 13,302 | +158 | +1.19% | skill 1/1; base 1/1 |
| codex | 33 | 29,618 | 40,759 | -11,141 | -27.33% | skill 1/1; base 1/1 |
| codex | 34 | 29,656 | 55,960 | -26,304 | -47.01% | skill 1/1; base 1/1 |
| codex | 35 | 29,631 | 40,949 | -11,318 | -27.64% | skill 1/1; base 1/1 |
| codex | 36 | 29,881 | 13,595 | +16,286 | +119.79% | skill 1/1; base 1/1 |
| codex | 37 | 29,861 | 13,521 | +16,340 | +120.85% | skill 1/1; base 1/1 |
| codex | 38 | 70,437 | 13,918 | +56,519 | +406.09% | skill 1/1; base 1/1 |
| codex | 39 | 65,968 | 13,519 | +52,449 | +387.97% | skill 1/1; base 1/1 |
| codex | 4 | 29,662 | 59,564 | -29,902 | -50.20% | skill 1/1; base 1/1 |
| codex | 40 | 64,006 | 49,634 | +14,372 | +28.96% | skill 1/1; base 1/1 |
| codex | 41 | 29,781 | 41,672 | -11,891 | -28.53% | skill 1/1; base 1/1 |
| codex | 42 | 29,767 | 41,621 | -11,854 | -28.48% | skill 1/1; base 1/1 |
| codex | 44 | 92,250 | 17,910 | +74,340 | +415.08% | skill 1/1; base 1/1 |
| codex | 45 | 49,228 | 58,457 | -9,229 | -15.79% | skill 1/1; base 1/1 |
| codex | 46 | 87,454 | 13,545 | +73,909 | +545.66% | skill 1/1; base 1/1 |
| codex | 47 | 29,635 | 13,329 | +16,306 | +122.33% | skill 1/1; base 1/1 |
| codex | 5 | 29,589 | 55,447 | -25,858 | -46.64% | skill 1/1; base 1/1 |
| codex | 55 | 29,612 | 40,761 | -11,149 | -27.35% | skill 1/1; base 1/1 |
| codex | 56 | 29,612 | 108,245 | -78,633 | -72.64% | skill 1/1; base 1/1 |
| codex | 58 | 29,642 | 27,080 | +2,562 | +9.46% | skill 1/1; base 1/1 |
| codex | 6 | 29,619 | 13,375 | +16,244 | +121.45% | skill 1/1; base 1/1 |
| codex | 7 | 29,710 | 13,391 | +16,319 | +121.87% | skill 1/1; base 1/1 |
| codex | 8 | 31,744 | 50,063 | -18,319 | -36.59% | skill 1/1; base 1/1 |
| codex | 9 | 22,394 | 22,399 | -5 | -0.02% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 5,048,124 | 5,348,964 | -300,840 | -5.62% | skill 98/98; base 98/98 |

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
- **MEDIUM** QUALITY/quality_efficiency: Large skill (5209 tokens, recommended max <5000). Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy (`skills/rtx-remix-modding/SKILL.md`)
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
