# Skill Benchmark: tao-port-huggingface-model

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `tao-port-huggingface-model`
- Validation status: `passed`
- Evaluation date: 2026-12-09
- Evaluator version: `1.6.15`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 1 evaluation tasks (1 positive)
- Dataset digest: `sha256:cdb8641ba96e98cc4a59bfa8943d0e59cbbc62efaa530441349e60524f3ea360` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261209_065030_373_2bdbaae08585`
- Source digest: `sha256:6c97d37f6cae622ad7bb78128a9ed1b5fb6291c5ec07eca51b64c4b244be1014` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| tao-port-huggingface-model | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-port-huggingface-model | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-port-huggingface-model | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-port-huggingface-model | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| tao-port-huggingface-model | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `tao-port-huggingface-model`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 92.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 75.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 88.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.0% → 77.6% (-15.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 559,351 | 56,931 | +502,420 | +882.51% | skill 1/1; base 1/1 |
| codex | tao-port-huggingface-model-basic | 559,351 | 56,931 | +502,420 | +882.51% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 559,351 | 56,931 | +502,420 | +882.51% | skill 1/1; base 1/1 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 51 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 25 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 1 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/phase-4-deploy.md and references/workflow-consistency.md:
  "### Step 9 — Implement TensorRT Engine Builder (`tao-deploy`)" in references/phase-4-deploy.md (lines 95-103)
  vs "# Build engine" in references/workflow-consistency.md (lines 733-747) (`references/phase-4-deploy.md:95`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/phase-4-deploy.md and references/workflow-consistency.md:
  "### Step 9 — Implement TensorRT Engine Builder (`tao-deploy`)" in references/phase-4-deploy.md (lines 107-119)
  vs "### Standard EvaluateConfig / InferenceConfig fields:" in references/workflow-consistency.md (lines 202-211)
  vs "### Standard GenTrtEngineConfig fields:" in references/workflow-consistency.md (lines 225-245)
  vs "### gen_trt_engine.yaml:" in references/workflow-consistency.md (lines 408-421) (`references/phase-4-deploy.md:107`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/phase-3-implementation.md and references/phase-5-packaging.md and references/repo-structure.md and references/tao-patterns.md and references/workflow-consistency.md:
  "# Then in experiment_spec.yaml: model.backbone.pretrained_backbone_path: /path/to/newarch_hf_weights.pth" in references/phase-3-implementation.md (lines 512-515)
  vs "### Step 12 — Package Native DL Backend (`tao-pytorch`)" in references/phase-5-packaging.md (lines 10-20)
  vs "### Step 13 — Package Deployment Backend (`tao-deploy`)" in references/phase-5-packaging.md (lines 21-29)
  vs "### `tao-pytorch/setup.py`" in references/repo-structure.md (lines 187-196)
  vs "### `tao-deploy/setup.py`" in references/repo-structure.md (lines 197-208)
  vs "### CLI Entrypoint (model-level CLI)" in references/tao-patterns.md (lines 358-374)
  vs "# In tao-pytorch/setup.py, entry_points.console_scripts:" in references/tao-patterns.md (lines 504-507)
  vs "# In tao-deploy/setup.py, entry_points.console_scripts:" in references/tao-patterns.md (lines 510-517)
  vs "# tao-pytorch entrypoint: nvidia_tao_pytorch/cv/<model_name>/entrypoint/<model_name>.py" in references/workflow-consistency.md (lines 100-111)
  vs "# tao-deploy entrypoint: nvidia_tao_deploy/cv/<model_name>/entrypoint/<model_name>.py" in references/workflow-consistency.md (lines 112-128) (`references/phase-3-implementation.md:512`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/phase-4-deploy.md and references/workflow-consistency.md:
  "### Step 9 — Implement TensorRT Engine Builder (`tao-deploy`)" in references/phase-4-deploy.md (lines 120-133)
  vs "### Step 9 — Implement TensorRT Engine Builder (`tao-deploy`)" in references/phase-4-deploy.md (lines 134-150)
  vs "### inference.yaml:" in references/workflow-consistency.md (lines 422-436)
  vs "### evaluate.yaml:" in references/workflow-consistency.md (lines 437-458) (`references/phase-4-deploy.md:120`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across SKILL.md and references/docker-patterns.md and references/hf-inspection.md and references/phase-0-prereqs.md and references/phase-1-inspection.md and references/phase-4-deploy.md and references/phase-6-container-tests.md and references/repo-structure.md and references/tao-patterns.md:
  "# TAO-HF Integration Skill" in SKILL.md (lines 8-15)
  vs "## Phase 1 — Information Gathering & Validation" in SKILL.md (lines 79-88)
  vs "## Phase 4 — Export, Deployment & TensorRT Integration" in SKILL.md (lines 113-124)
  vs "## Phase 6 — Container Testing & End-to-End Validation" in SKILL.md (lines 143-154)
  vs "## 2. TAO Toolkit Container Images" in references/docker-patterns.md (lines 60-78)
  vs "## 3. Phase 0 Image Preparation Pattern" in references/docker-patterns.md (lines 79-85)
  vs "# Remove pre-installed TAO packages so the local /workspace clones can be installed at run time." in references/docker-patterns.md (lines 86-115)
  vs "## 8. Summary checklist" in references/hf-inspection.md (lines 178-188)
  vs "(preamble)" in references/phase-0-prereqs.md (lines 1-7)
  vs "### Ask the user for the TAO Toolkit container images" in references/phase-0-prereqs.md (lines 80-105)
  vs "### Pull and prepare the TAO Toolkit images" in references/phase-0-prereqs.md (lines 106-112)
  vs "#   Removes the pre-installed nvidia_tao_pytorch + nvidia_tao_core wheels (and their console_scripts)." in references/phase-0-prereqs.md (lines 119-122)
  vs "# Remove pre-installed TAO packages so the local /workspace clones can be installed at run time." in references/phase-0-prereqs.md (lines 123-127)
  vs "# Prepare the tao-deploy image" in references/phase-0-prereqs.md (lines 128-135)
  vs "# Prepare the tao-dataservices image (optional)" in references/phase-0-prereqs.md (lines 136-159)
  vs "# These should ALL print "not installed" — confirming the pre-installed packages were removed" in references/phase-0-prereqs.md (lines 160-180)
  vs "(preamble)" in references/phase-1-inspection.md (lines 1-7)
  vs "## Contents" in references/phase-1-inspection.md (lines 12-24)
  vs "### Phase 1 Gate — Confirm before proceeding:" in references/phase-1-inspection.md (lines 202-213)
  vs "(preamble)" in references/phase-4-deploy.md (lines 1-7)
  vs "## Contents" in references/phase-4-deploy.md (lines 12-21)
  vs "### Step 9 — Implement TensorRT Engine Builder (`tao-deploy`)" in references/phase-4-deploy.md (lines 80-80)
  vs "### Step 9 — Implement TensorRT Engine Builder (`tao-deploy`)" in references/phase-4-deploy.md (lines 104-104)
  vs "(preamble)" in references/phase-6-container-tests.md (lines 1-7)
  vs "## Contents" in references/phase-6-container-tests.md (lines 12-41)
  vs "### Local TAO Toolkit Image Tags" in references/phase-6-container-tests.md (lines 42-54)
  vs "# Preparation sanity check — these should all print "not installed"" in references/phase-6-container-tests.md (lines 62-70)
  vs "# tao-pytorch wheel" in references/phase-6-container-tests.md (lines 179-188)
  vs "# tao-deploy wheel" in references/phase-6-container-tests.md (lines 189-201)
  vs "### Step 22 — End-to-End Pipeline Validation" in references/phase-6-container-tests.md (lines 202-266)
  vs "## `tao-deploy` — TensorRT Engine Build, TRT Inference & Evaluation" in references/repo-structure.md (lines 102-144)
  vs "### Task-specific builder" in references/tao-patterns.md (lines 418-424) (`SKILL.md:8`)
- 71 additional finding(s) are available in the full evaluation artifacts.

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
