## Description: <br>
OneFormer unifies panoptic, instance, and semantic image segmentation with a single architecture using task-conditioned queries. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to train, evaluate, export, quantize, and run inference for NVIDIA TAO OneFormer models, including AutoML-enabled training and TensorRT deployment workflows. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [OneFormer deployment guidance](references/tao-deploy-oneformer.md) <br>
- [Model and AutoML metadata](references/skill_info.yaml) <br>
- [Training specification template](references/spec_template_train.yaml) <br>
- [Evaluation specification template](references/spec_template_evaluate.yaml) <br>
- [Inference specification template](references/spec_template_inference.yaml) <br>
- [Export specification template](references/spec_template_export.yaml) <br>
- [Quantization specification template](references/spec_template_quantize.yaml) <br>
- [TensorRT engine specification template](references/spec_template_gen_trt_engine.yaml) <br>
- [Deployment evaluation specification template](references/spec_template_deploy_evaluate.yaml) <br>
- [Deployment TensorRT engine specification template](references/spec_template_deploy_gen_trt_engine.yaml) <br>
- [Deployment inference specification template](references/spec_template_deploy_inference.yaml) <br>
- [Deployment metadata](references/tao-deploy-oneformer.skill_info.yaml) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Files] <br>
**Output Format:** [Markdown guidance with code blocks and YAML specification overrides; workflow artifacts include model checkpoints, ONNX exports, TensorRT engines, segmentation predictions, and evaluation metrics.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Training defaults to AutoML when enabled and supported by packaged schemas and templates; non-training actions remain in this model skill. Checkpoint-dependent actions use the resolved selected checkpoint.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, equally weighting goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: final-answer correctness against the reference answer.
- `skill_execution`: whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: whether the user's goal was achieved.
- `behavior_check`: whether the expected workflow behavior was followed.
- `skill_efficiency`: tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency`: actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate.

Positive-case routing is scored under Discoverability. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or alter the publication verdict.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision near thresholds; uplift is derived from displayed scores in percentage points. Token Usage reports prompt plus completion tokens, including cached reads once. Efficiency uses `(prompt - cached) + completion`. Token Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs and is never estimated.

Tier 1 analyzer provenance records nondeterministic / provider_defaults behavior; provider was not recorded. Temperature and reasoning effort were not set and used provider defaults; seed was unset. None of these controls was forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 97.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 93.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.8% → 86.2% (-6.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
