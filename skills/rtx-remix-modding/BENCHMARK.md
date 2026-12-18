# Skill Benchmark: rtx-remix-modding

> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

## Evaluation Metadata

- Skill: `rtx-remix-modding`
- Validation status: `failed`
- Evaluation date: 2026-12-18
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 59 evaluation tasks (56 positive, 3 negative)
- Dataset digest: `sha256:a7529d129c5c2ab819f7b67237dfa02d2b69d1c02ef722432992d65a161ffe87` (skill-evaluator-dataset-snapshot/1)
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
| Overall | 83.4% — baseline ran, but no comparable score was available; uplift unavailable | 82.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 99.2% → 100.0% (+0.8 points) | 89.8% → 99.2% (+9.4 points) |
| Correctness | 43.1% → 80.7% (+37.6 points) | 32.5% → 77.6% (+45.1 points) |
| Discoverability | 91.8% — baseline ran, but no comparable score was available; uplift unavailable | 93.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 32.7% → 47.3% (+14.6 points) | 31.8% → 47.6% (+15.8 points) |
| Efficiency | 97.3% — baseline ran, but no comparable score was available; uplift unavailable | 95.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.9% → 94.6% (-2.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.0% → 91.8% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 3,852,619 | 3,678,524 | +174,095 | +4.73% | skill 59/59; base 59/59 |
| claude-code | 1 | 55,912 | 74,707 | -18,795 | -25.16% | skill 1/1; base 1/1 |
| claude-code | 10 | 25,036 | 25,614 | -578 | -2.26% | skill 1/1; base 1/1 |
| claude-code | 11 | 55,730 | 125,823 | -70,093 | -55.71% | skill 1/1; base 1/1 |
| claude-code | 12 | 24,672 | 24,589 | +83 | +0.34% | skill 1/1; base 1/1 |
| claude-code | 13 | 24,614 | 24,546 | +68 | +0.28% | skill 1/1; base 1/1 |
| claude-code | 14 | 24,713 | 24,749 | -36 | -0.15% | skill 1/1; base 1/1 |
| claude-code | 15 | 161,898 | 25,901 | +135,997 | +525.06% | skill 1/1; base 1/1 |
| claude-code | 16 | 171,161 | 74,221 | +96,940 | +130.61% | skill 1/1; base 1/1 |
| claude-code | 17 | 56,274 | 74,026 | -17,752 | -23.98% | skill 1/1; base 1/1 |
| claude-code | 18 | 49,257 | 74,339 | -25,082 | -33.74% | skill 1/1; base 1/1 |
| claude-code | 19 | 55,830 | 100,669 | -44,839 | -44.54% | skill 1/1; base 1/1 |
| claude-code | 2 | 55,893 | 98,790 | -42,897 | -43.42% | skill 1/1; base 1/1 |
| claude-code | 20 | 88,451 | 150,825 | -62,374 | -41.36% | skill 1/1; base 1/1 |
| claude-code | 21 | 55,878 | 128,644 | -72,766 | -56.56% | skill 1/1; base 1/1 |
| claude-code | 22 | 56,132 | 124,153 | -68,021 | -54.79% | skill 1/1; base 1/1 |
| claude-code | 23 | 81,148 | 73,129 | +8,019 | +10.97% | skill 1/1; base 1/1 |
| claude-code | 24 | 55,727 | 122,902 | -67,175 | -54.66% | skill 1/1; base 1/1 |
| claude-code | 25 | 55,815 | 99,071 | -43,256 | -43.66% | skill 1/1; base 1/1 |
| claude-code | 26 | 55,840 | 123,736 | -67,896 | -54.87% | skill 1/1; base 1/1 |
| claude-code | 27 | 55,907 | 97,982 | -42,075 | -42.94% | skill 1/1; base 1/1 |
| claude-code | 28 | 55,933 | 98,953 | -43,020 | -43.48% | skill 1/1; base 1/1 |
| claude-code | 29 | 56,501 | 24,860 | +31,641 | +127.28% | skill 1/1; base 1/1 |
| claude-code | 3 | 56,152 | 97,859 | -41,707 | -42.62% | skill 1/1; base 1/1 |
| claude-code | 30 | 56,434 | 24,465 | +31,969 | +130.67% | skill 1/1; base 1/1 |
| claude-code | 31 | 56,533 | 24,546 | +31,987 | +130.31% | skill 1/1; base 1/1 |
| claude-code | 32 | 24,092 | 24,015 | +77 | +0.32% | skill 1/1; base 1/1 |
| claude-code | 33 | 55,843 | 74,730 | -18,887 | -25.27% | skill 1/1; base 1/1 |
| claude-code | 34 | 55,798 | 151,533 | -95,735 | -63.18% | skill 1/1; base 1/1 |
| claude-code | 35 | 55,951 | 73,713 | -17,762 | -24.10% | skill 1/1; base 1/1 |
| claude-code | 36 | 56,541 | 24,625 | +31,916 | +129.61% | skill 1/1; base 1/1 |
| claude-code | 37 | 92,579 | 24,724 | +67,855 | +274.45% | skill 1/1; base 1/1 |
| claude-code | 38 | 125,475 | 25,359 | +100,116 | +394.79% | skill 1/1; base 1/1 |
| claude-code | 39 | 91,818 | 24,741 | +67,077 | +271.12% | skill 1/1; base 1/1 |
| claude-code | 4 | 55,986 | 49,569 | +6,417 | +12.95% | skill 1/1; base 1/1 |
| claude-code | 40 | 56,776 | 99,771 | -42,995 | -43.09% | skill 1/1; base 1/1 |
| claude-code | 41 | 55,988 | 74,677 | -18,689 | -25.03% | skill 1/1; base 1/1 |
| claude-code | 42 | 56,321 | 74,460 | -18,139 | -24.36% | skill 1/1; base 1/1 |
| claude-code | 44 | 195,120 | 25,187 | +169,933 | +674.69% | skill 1/1; base 1/1 |
| claude-code | 45 | 125,308 | 126,098 | -790 | -0.63% | skill 1/1; base 1/1 |
| claude-code | 46 | 57,073 | 24,661 | +32,412 | +131.43% | skill 1/1; base 1/1 |
| claude-code | 47 | 55,949 | 24,332 | +31,617 | +129.94% | skill 1/1; base 1/1 |
| claude-code | 5 | 55,830 | 98,617 | -42,787 | -43.39% | skill 1/1; base 1/1 |
| claude-code | 55 | 55,874 | 73,805 | -17,931 | -24.30% | skill 1/1; base 1/1 |
| claude-code | 56 | 55,994 | 98,905 | -42,911 | -43.39% | skill 1/1; base 1/1 |
| claude-code | 58 | 56,017 | 74,136 | -18,119 | -24.44% | skill 1/1; base 1/1 |
| claude-code | 59 | 91,057 | 25,208 | +65,849 | +261.22% | skill 1/1; base 1/1 |
| claude-code | 6 | 55,714 | 24,224 | +31,490 | +130.00% | skill 1/1; base 1/1 |
| claude-code | 60 | 56,498 | 24,573 | +31,925 | +129.92% | skill 1/1; base 1/1 |
| claude-code | 61 | 56,189 | 24,297 | +31,892 | +131.26% | skill 1/1; base 1/1 |
| claude-code | 62 | 56,668 | 24,606 | +32,062 | +130.30% | skill 1/1; base 1/1 |
| claude-code | 63 | 57,352 | 25,141 | +32,211 | +128.12% | skill 1/1; base 1/1 |
| claude-code | 64 | 56,109 | 24,610 | +31,499 | +127.99% | skill 1/1; base 1/1 |
| claude-code | 65 | 56,707 | 24,766 | +31,941 | +128.97% | skill 1/1; base 1/1 |
| claude-code | 66 | 56,550 | 25,104 | +31,446 | +125.26% | skill 1/1; base 1/1 |
| claude-code | 67 | 56,563 | 24,491 | +32,072 | +130.95% | skill 1/1; base 1/1 |
| claude-code | 68 | 56,789 | 24,632 | +32,157 | +130.55% | skill 1/1; base 1/1 |
| claude-code | 7 | 82,450 | 73,995 | +8,455 | +11.43% | skill 1/1; base 1/1 |
| claude-code | 8 | 76,095 | 76,358 | -263 | -0.34% | skill 1/1; base 1/1 |
| claude-code | 9 | 50,104 | 49,762 | +342 | +0.69% | skill 1/1; base 1/1 |
| codex | All cases | 2,539,591 | 2,002,733 | +536,858 | +26.81% | skill 59/59; base 59/59 |
| codex | 1 | 29,677 | 56,266 | -26,589 | -47.26% | skill 1/1; base 1/1 |
| codex | 10 | 17,883 | 17,816 | +67 | +0.38% | skill 1/1; base 1/1 |
| codex | 11 | 29,599 | 41,179 | -11,580 | -28.12% | skill 1/1; base 1/1 |
| codex | 12 | 46,286 | 13,427 | +32,859 | +244.72% | skill 1/1; base 1/1 |
| codex | 13 | 63,605 | 13,361 | +50,244 | +376.05% | skill 1/1; base 1/1 |
| codex | 14 | 29,945 | 13,388 | +16,557 | +123.67% | skill 1/1; base 1/1 |
| codex | 15 | 49,328 | 22,690 | +26,638 | +117.40% | skill 1/1; base 1/1 |
| codex | 16 | 48,837 | 56,107 | -7,270 | -12.96% | skill 1/1; base 1/1 |
| codex | 17 | 48,862 | 41,514 | +7,348 | +17.70% | skill 1/1; base 1/1 |
| codex | 18 | 29,727 | 27,298 | +2,429 | +8.90% | skill 1/1; base 1/1 |
| codex | 19 | 29,621 | 42,278 | -12,657 | -29.94% | skill 1/1; base 1/1 |
| codex | 2 | 29,667 | 42,015 | -12,348 | -29.39% | skill 1/1; base 1/1 |
| codex | 20 | 48,944 | 73,258 | -24,314 | -33.19% | skill 1/1; base 1/1 |
| codex | 21 | 29,656 | 56,638 | -26,982 | -47.64% | skill 1/1; base 1/1 |
| codex | 22 | 29,684 | 57,169 | -27,485 | -48.08% | skill 1/1; base 1/1 |
| codex | 23 | 29,617 | 55,578 | -25,961 | -46.71% | skill 1/1; base 1/1 |
| codex | 24 | 29,623 | 40,684 | -11,061 | -27.19% | skill 1/1; base 1/1 |
| codex | 25 | 29,644 | 55,309 | -25,665 | -46.40% | skill 1/1; base 1/1 |
| codex | 26 | 65,604 | 41,710 | +23,894 | +57.29% | skill 1/1; base 1/1 |
| codex | 27 | 29,638 | 56,382 | -26,744 | -47.43% | skill 1/1; base 1/1 |
| codex | 28 | 29,628 | 26,990 | +2,638 | +9.77% | skill 1/1; base 1/1 |
| codex | 29 | 30,069 | 13,544 | +16,525 | +122.01% | skill 1/1; base 1/1 |
| codex | 3 | 29,636 | 59,254 | -29,618 | -49.98% | skill 1/1; base 1/1 |
| codex | 30 | 29,816 | 13,477 | +16,339 | +121.24% | skill 1/1; base 1/1 |
| codex | 31 | 29,827 | 41,036 | -11,209 | -27.32% | skill 1/1; base 1/1 |
| codex | 32 | 13,412 | 13,298 | +114 | +0.86% | skill 1/1; base 1/1 |
| codex | 33 | 29,621 | 40,692 | -11,071 | -27.21% | skill 1/1; base 1/1 |
| codex | 34 | 29,680 | 41,749 | -12,069 | -28.91% | skill 1/1; base 1/1 |
| codex | 35 | 29,647 | 54,927 | -25,280 | -46.02% | skill 1/1; base 1/1 |
| codex | 36 | 29,874 | 13,475 | +16,399 | +121.70% | skill 1/1; base 1/1 |
| codex | 37 | 29,918 | 13,466 | +16,452 | +122.17% | skill 1/1; base 1/1 |
| codex | 38 | 90,164 | 17,805 | +72,359 | +406.40% | skill 1/1; base 1/1 |
| codex | 39 | 63,661 | 13,457 | +50,204 | +373.07% | skill 1/1; base 1/1 |
| codex | 4 | 29,715 | 56,506 | -26,791 | -47.41% | skill 1/1; base 1/1 |
| codex | 40 | 71,594 | 45,965 | +25,629 | +55.76% | skill 1/1; base 1/1 |
| codex | 41 | 29,793 | 74,149 | -44,356 | -59.82% | skill 1/1; base 1/1 |
| codex | 42 | 29,798 | 41,235 | -11,437 | -27.74% | skill 1/1; base 1/1 |
| codex | 44 | 88,909 | 14,030 | +74,879 | +533.71% | skill 1/1; base 1/1 |
| codex | 45 | 49,187 | 73,599 | -24,412 | -33.17% | skill 1/1; base 1/1 |
| codex | 46 | 86,757 | 13,558 | +73,199 | +539.90% | skill 1/1; base 1/1 |
| codex | 47 | 29,643 | 13,398 | +16,245 | +121.25% | skill 1/1; base 1/1 |
| codex | 5 | 29,616 | 40,619 | -11,003 | -27.09% | skill 1/1; base 1/1 |
| codex | 55 | 29,606 | 40,922 | -11,316 | -27.65% | skill 1/1; base 1/1 |
| codex | 56 | 89,060 | 88,816 | +244 | +0.27% | skill 1/1; base 1/1 |
| codex | 58 | 29,620 | 27,157 | +2,463 | +9.07% | skill 1/1; base 1/1 |
| codex | 59 | 70,117 | 13,700 | +56,417 | +411.80% | skill 1/1; base 1/1 |
| codex | 6 | 29,612 | 13,318 | +16,294 | +122.35% | skill 1/1; base 1/1 |
| codex | 60 | 49,257 | 29,496 | +19,761 | +67.00% | skill 1/1; base 1/1 |
| codex | 61 | 29,705 | 13,352 | +16,353 | +122.48% | skill 1/1; base 1/1 |
| codex | 62 | 64,244 | 13,467 | +50,777 | +377.05% | skill 1/1; base 1/1 |
| codex | 63 | 47,308 | 17,521 | +29,787 | +170.01% | skill 1/1; base 1/1 |
| codex | 64 | 29,686 | 13,409 | +16,277 | +121.39% | skill 1/1; base 1/1 |
| codex | 65 | 65,964 | 13,465 | +52,499 | +389.89% | skill 1/1; base 1/1 |
| codex | 66 | 66,331 | 17,801 | +48,530 | +272.63% | skill 1/1; base 1/1 |
| codex | 67 | 86,837 | 13,498 | +73,339 | +543.33% | skill 1/1; base 1/1 |
| codex | 68 | 29,766 | 13,412 | +16,354 | +121.94% | skill 1/1; base 1/1 |
| codex | 7 | 64,183 | 40,897 | +23,286 | +56.94% | skill 1/1; base 1/1 |
| codex | 8 | 80,658 | 45,884 | +34,774 | +75.79% | skill 1/1; base 1/1 |
| codex | 9 | 22,225 | 26,322 | -4,097 | -15.56% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 6,392,210 | 5,681,257 | +710,953 | +12.51% | skill 118/118; base 118/118 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 19 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 1 finding(s) |
| Tier 3 | Live agent evaluation | **FAILED** | 1 validator(s); 0 finding(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/code-mode.md and references/tool-mode.md:
  "### Import a file" in references/code-mode.md (lines 127-160)
  vs "## `import_asset`" in references/tool-mode.md (lines 14-42) (`references/code-mode.md:127`)
- **MEDIUM** QUALITY/quality_efficiency: Large skill (5633 tokens, recommended max <5000). Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** QUALITY/quality_efficiency: Deeply nested references in code-mode.md (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** SCHEMA/body_recommended_section: Missing recommended section: '## Examples' (`skills/rtx-remix-modding/SKILL.md`)
- **MEDIUM** SECURITY/skillspector_execution_failure: skillspector scan did not execute reliably (agent-control analysis limitation): references/code-mode.md [static; obfuscated_instruction_text; analyzers=static_patterns_agent_snooping,static_patterns_anti_refusal,static_patterns_deserialization,static_patterns_excessive_agency,static_patterns_harmful_content,static_patterns_memory_poisoning,static_patterns_privilege_escalation,static_patterns_prompt_injection,static_patterns_rogue_agent,static_patterns_ssrf,static_patterns_supply_chain,static_patterns_system_prompt_leakage,static_patterns_tool_misuse]: Obfuscated instruction text could not be fully evaluated by the deterministic layer. (`.`)
- 15 additional finding(s) are available in the full evaluation artifacts.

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
