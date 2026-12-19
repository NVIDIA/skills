# Skill Benchmark: ai4m-vfx-sdk-troubleshoot

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `ai4m-vfx-sdk-troubleshoot`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 13 evaluation tasks (11 positive, 2 negative)
- Dataset digest: `sha256:c82ed900dfd14e03881fa0e4ed3c47880a147f7bde55db1af371081c3f8c684d` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_045500_5254_b7983798b993`
- Source digest: `sha256:e0b757b3328d3d6bc5ae52fe1d0c880ca372199417a73e34580d52a01e2df719` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| ai4m-vfx-sdk-troubleshoot | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-troubleshoot | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-troubleshoot | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-troubleshoot | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| ai4m-vfx-sdk-troubleshoot | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `ai4m-vfx-sdk-troubleshoot`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | 93.1% — baseline ran, but no comparable score was available; uplift unavailable | 84.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 96.2% (-3.8 points) | 92.3% → 100.0% (+7.7 points) |
| Correctness | 66.2% → 95.4% (+29.2 points) | 66.2% → 89.2% (+23.0 points) |
| Discoverability | 91.4% — baseline ran, but no comparable score was available; uplift unavailable | 93.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 35.2% → 87.9% (+52.7 points) | 44.6% → 69.7% (+25.1 points) |
| Efficiency | 94.6% — baseline ran, but no comparable score was available; uplift unavailable | 72.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 96.6% → 94.4% (-2.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.7% → 87.7% (+4.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,615,161 | 1,195,252 | +419,909 | +35.13% | skill 13/13; base 13/13 |
| claude-code | vfx-sdk-troubleshoot-black-output-own-code-005 | 113,148 | 50,413 | +62,735 | +124.44% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-cmake-feature-skip-001 | 151,216 | 124,247 | +26,969 | +21.71% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-credentials-011 | 139,660 | 76,002 | +63,658 | +83.76% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-dll-not-found-002 | 145,329 | 74,498 | +70,831 | +95.08% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-git-bash-127-013 | 82,949 | 75,427 | +7,522 | +9.97% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-moov-atom-004 | 140,142 | 73,780 | +66,362 | +89.95% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-negative-first-install-009 | 110,547 | 220,789 | -110,242 | -49.93% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-negative-run-media-010 | 128,071 | 126,205 | +1,866 | +1.48% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-nvcv-load-error-003 | 112,854 | 49,761 | +63,093 | +126.79% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-slow-performance-007 | 144,912 | 50,657 | +94,255 | +186.07% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-triton-connect-006 | 113,086 | 49,956 | +63,130 | +126.37% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-unresolved-report-008 | 121,475 | 100,380 | +21,095 | +21.02% | skill 1/1; base 1/1 |
| claude-code | vfx-sdk-troubleshoot-vague-012 | 111,772 | 123,137 | -11,365 | -9.23% | skill 1/1; base 1/1 |
| codex | All cases | 908,570 | 894,498 | +14,072 | +1.57% | skill 13/13; base 13/13 |
| codex | vfx-sdk-troubleshoot-black-output-own-code-005 | 60,890 | 47,287 | +13,603 | +28.77% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-cmake-feature-skip-001 | 61,667 | 112,939 | -51,272 | -45.40% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-credentials-011 | 68,896 | 40,973 | +27,923 | +68.15% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-dll-not-found-002 | 72,221 | 57,423 | +14,798 | +25.77% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-git-bash-127-013 | 57,561 | 69,935 | -12,374 | -17.69% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-moov-atom-004 | 74,822 | 54,221 | +20,601 | +37.99% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-negative-first-install-009 | 48,540 | 55,057 | -6,517 | -11.84% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-negative-run-media-010 | 56,952 | 58,018 | -1,066 | -1.84% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-nvcv-load-error-003 | 78,944 | 74,548 | +4,396 | +5.90% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-slow-performance-007 | 78,079 | 201,341 | -123,262 | -61.22% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-triton-connect-006 | 75,929 | 68,378 | +7,551 | +11.04% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-unresolved-report-008 | 110,871 | 13,691 | +97,180 | +709.81% | skill 1/1; base 1/1 |
| codex | vfx-sdk-troubleshoot-vague-012 | 63,198 | 40,687 | +22,511 | +55.33% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 2,523,731 | 2,089,750 | +433,981 | +20.77% | skill 26/26; base 26/26 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 3 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 13 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **LOW** QUALITY/quality_discoverability: Description very long (213 chars, recommend 50-150) (`skills/ai4m-vfx-sdk-troubleshoot/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Inputs section does not distinguish required and optional values (`skills/ai4m-vfx-sdk-troubleshoot/SKILL.md`)
- **LOW** SCHEMA/author_format: Author must be of the form 'Name <email@host>' (`skills/ai4m-vfx-sdk-troubleshoot/SKILL.md`)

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
