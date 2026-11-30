# Skill Benchmark: bench-perf-oss

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `bench-perf-oss`
- Validation status: `passed`
- Evaluation date: 2026-11-30
- Evaluator version: `1.6.10`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 11 evaluation tasks (9 positive, 2 negative)
- Dataset digest: `sha256:84f4a60929fe1591ebfdb376f2313a0123288921678895e37f156e774ec52c2b` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261130_063444_271_733d3aeac042`
- Source digest: `sha256:4eecb09a7e8acd2c03995b631b60dfdcb9a30938666d4dda0337ccf8bb35162e` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| bench-perf-oss | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| bench-perf-oss | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| bench-perf-oss | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| bench-perf-oss | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| bench-perf-oss | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `bench-perf-oss`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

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
| Overall | Not available | 90.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | Not available | 100.0% → 100.0% (±0.0 points) |
| Correctness | Not available | 87.3% → 100.0% (+12.7 points) |
| Discoverability | Not available | 83.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | Not available | 80.4% → 81.0% (+0.6 points) |
| Efficiency | Not available | 87.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.7% → 88.1% (-1.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 2,606,615 | 1,487,864 | +1,118,751 | +75.19% | skill 11/11; base 11/11 |
| claude-code | bench-perf-oss-001-manifest | 490,642 | 289,546 | +201,096 | +69.45% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-002-input-parity | 220,749 | 109,532 | +111,217 | +101.54% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-003-protenix-lock | 316,670 | 111,666 | +205,004 | +183.59% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-004-boltz-quality | 176,530 | 0 | +176,530 | N/A | skill 1/1; base 1/1; Baseline total tokens are zero; percentage change is undefined. |
| claude-code | bench-perf-oss-005-artifact-audit | 291,176 | 162,338 | +128,838 | +79.36% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-006-speedup-aggregation | 234,603 | 234,668 | -65 | -0.03% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-007-checkpoint-gate | 230,516 | 109,664 | +120,852 | +110.20% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-008-affinity-negative | 107,159 | 106,648 | +511 | +0.48% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-009-throughput-negative | 106,253 | 106,208 | +45 | +0.04% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-010-of2-role-lock | 256,189 | 112,206 | +143,983 | +128.32% | skill 1/1; base 1/1 |
| claude-code | bench-perf-oss-011-approximate-control | 176,128 | 145,388 | +30,740 | +21.14% | skill 1/1; base 1/1 |
| codex | All cases | 1,904,211 | 1,213,328 | +690,883 | +56.94% | skill 11/11; base 11/11 |
| codex | bench-perf-oss-001-manifest | 348,960 | 214,568 | +134,392 | +62.63% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-002-input-parity | 195,163 | 75,694 | +119,469 | +157.83% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-003-protenix-lock | 273,166 | 123,526 | +149,640 | +121.14% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-004-boltz-quality | 126,448 | 87,349 | +39,099 | +44.76% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-005-artifact-audit | 174,170 | 119,611 | +54,559 | +45.61% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-006-speedup-aggregation | 122,105 | 140,027 | -17,922 | -12.80% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-007-checkpoint-gate | 181,777 | 103,756 | +78,021 | +75.20% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-008-affinity-negative | 71,053 | 69,715 | +1,338 | +1.92% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-009-throughput-negative | 70,600 | 56,298 | +14,302 | +25.40% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-010-of2-role-lock | 148,175 | 90,296 | +57,879 | +64.10% | skill 1/1; base 1/1 |
| codex | bench-perf-oss-011-approximate-control | 192,594 | 132,488 | +60,106 | +45.37% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,510,826 | 2,701,192 | +1,809,634 | +66.99% | skill 22/22; base 22/22 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 44 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 7 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 11 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across measurement.md and workflow.md:
  "## GPU inventory" in measurement.md (lines 730-775)
  vs "### GPU inventory" in workflow.md (lines 121-149) (`measurement.md:730`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across measurement.md and models/of2.md and no-pipeline.md and workflow.md:
  "## OSS `torch.compile`" in measurement.md (lines 234-276)
  vs "### Fast synthetic compile probe" in measurement.md (lines 303-308)
  vs "### Fast synthetic compile probe" in measurement.md (lines 332-340)
  vs "### Fast synthetic compile probe" in measurement.md (lines 365-366)
  vs "### Track recompiles on warmup" in measurement.md (lines 538-591)
  vs "### How to read the deltas" in measurement.md (lines 592-637)
  vs "### Compile retry ladder" in measurement.md (lines 650-674)
  vs "### Compile retry ladder" in measurement.md (lines 676-680)
  vs "### Compile retry ladder" in measurement.md (lines 689-691)
  vs "## Warmup and repeats" in measurement.md (lines 701-729)
  vs "## Result JSON" in measurement.md (lines 919-925)
  vs "## Compile — Evoformer only" in models/of2.md (lines 503-557)
  vs "# per sample. Do not torch.compile(oss_compiled) as a whole." in no-pipeline.md (lines 98-105)
  vs "### Locked inference config" in workflow.md (lines 347-353)
  vs "### Locked inference config" in workflow.md (lines 354-371)
  vs "### Processor path, OSS side — `$WORKDIR/bench/run_oss.py`" in workflow.md (lines 525-568) (`measurement.md:234`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across measurement.md and workflow.md:
  "## BioIR pretrained config" in measurement.md (lines 112-141)
  vs "### Locked inference config" in workflow.md (lines 321-334) (`measurement.md:112`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across deepspeed-evoformer.md and environment.md and models/of2.md and models/of3.md:
  "# DeepSpeed `evoformer_attn` — source build" in deepspeed-evoformer.md (lines 19-29)
  vs "## Build" in deepspeed-evoformer.md (lines 63-93)
  vs "## Verify before any forward" in deepspeed-evoformer.md (lines 158-220)
  vs "# Environment setup — BioIR vs OSS" in environment.md (lines 19-29)
  vs "## Step 3 — Diff and classify conflicts" in environment.md (lines 378-426)
  vs "# Keep the current BioIR interpreter untouched." in environment.md (lines 693-732)
  vs "## Step 5 — Shared environment" in environment.md (lines 733-751)
  vs "## OpenFold2 / OpenFold3 — DeepSpeed Evoformer kernel" in environment.md (lines 752-769)
  vs "# nothing — see deepspeed-evoformer.md." in environment.md (lines 784-834)
  vs "## Environment and kernels" in models/of2.md (lines 204-246)
  vs "## OSS runtime configuration" in models/of3.md (lines 77-127) (`deepspeed-evoformer.md:19`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across samples.md and workflow.md:
  "## Manifest fields" in samples.md (lines 235-267)
  vs "### Sample manifest" in workflow.md (lines 203-248) (`samples.md:235`)
- 46 additional finding(s) are available in the full evaluation artifacts.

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
