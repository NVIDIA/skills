## Description: <br>
Fine-tune HuggingFace CV, VLM, and LLM models on local NVIDIA GPUs inside an NGC PyTorch container when no dedicated TAO model skill matches. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and ML engineers use this skill to generate reproducible HuggingFace fine-tuning pipelines, smoke-test and train models, evaluate results, and run inference on local NVIDIA GPUs. It can also publish model artifacts to the HuggingFace Hub and emit a self-contained rerun skill, but defers to dedicated model skills when the model-owner registry finds a match. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Core rules](references/core-rules.md) <br>
- [Detailed workflow](references/detailed-workflow.md) <br>
- [Research priorities](references/research-priorities.md) <br>
- [Model discovery](references/model-discovery.md) <br>
- [Dataset recommendations](references/dataset-recommendations.md) <br>
- [Dataset sources](references/dataset-sources.md) <br>
- [Dataset patterns](references/dataset-patterns.md) <br>
- [Hardware and container guidance](references/hardware-container.md) <br>
- [Compatibility workarounds](references/compat-workarounds.md) <br>
- [Computer vision scripts](references/cv-scripts.md) <br>
- [VLM scripts](references/vlm-scripts.md) <br>
- [Docker runs](references/docker-runs.md) <br>
- [Hub publishing](references/hub-push.md) <br>
- [Pipeline skill template](references/pipeline-skill-template.md) <br>
- [Deliverables](references/deliverables.md) <br>
- [Error playbook](references/error-playbook.md) <br>
- [Progress tracking](references/progress-tracking.md) <br>
- [Testing](references/testing.md) <br>
- [Reporting](references/reporting.md) <br>
- [Intake and preflight workflow](references/workflow-intake-preflight.md) <br>
- [Generation and training workflow](references/workflow-generate-train.md) <br>
- [Publishing and rerun workflow](references/workflow-push-rerun.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Configuration instructions, Shell commands, Files, Analysis] <br>
**Output Format:** [Python training, evaluation, and inference scripts; YAML configuration; Dockerfile and dependency files; model checkpoints; JSON evaluation results; inference samples; Markdown model cards and rerun skills; optional HTML/PDF reports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Configuration is stored in output_dir/config.yaml; full training is gated on a one-step real-data smoke test; outputs include five inference samples and baseline evaluation unless skipped. Hub publishing, progress logs, reports, and generated unit tests are configurable.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (4 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the skill avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether the expected workflow behavior was followed.
- `skill_efficiency`: measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency`: measures actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Scoring and comparison interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. The benchmark lists an Overall score but does not specify its aggregation formula.

Baseline means the same task attempted without the target skill. Uplift is measured in percentage points from the displayed scores. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline. Only Token Efficiency is comparable in the Efficiency comparison because the full dimension scores use different evaluator sources.

Token Usage reports prompt plus completion tokens, with cached reads included in prompt tokens and not added twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs and is not estimated.

Tier 1 static-scan provenance records SkillSpector analyzer revision `2.13.5` using `openai/openai/gpt-5.2` through the openai adapter for `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. Provider was not recorded; determinism was `nondeterministic / provider_defaults`, with temperature and reasoning effort left at provider defaults and seed unset. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 81.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 50.0% → 80.0% (+30.0 points) |
| Discoverability | 67.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 26.0% → 66.7% (+40.7 points) |
| Efficiency | 93.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.7% → 86.2% (-6.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
