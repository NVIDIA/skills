## Description: <br>
PyTorch-based TAO image classification supports a wide range of backbones, including FAN, EfficientNet, and ResNet, with distillation and quantization for deployment. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to train, evaluate, distill, quantize, export, and run inference for TAO PyTorch image-classification models, including TensorRT deployment workflows. Training defaults to the AutoML workflow when the required packaged schema and template are available, with a per-run option for plain training. <br>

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
- [TAO Deploy Image Classification](references/tao-deploy-image-classification.md) <br>
- [Model metadata and AutoML enablement](references/skill_info.yaml) <br>
- [Training specification template](references/spec_template_train.yaml) <br>
- [Distillation specification template](references/spec_template_distill.yaml) <br>
- [Quantization specification template](references/spec_template_quantize.yaml) <br>
- [Evaluation specification template](references/spec_template_evaluate.yaml) <br>
- [Export specification template](references/spec_template_export.yaml) <br>
- [Inference specification template](references/spec_template_inference.yaml) <br>
- [TensorRT engine generation specification template](references/spec_template_gen_trt_engine.yaml) <br>
- [TAO Deploy TensorRT engine generation specification template](references/spec_template_deploy_gen_trt_engine.yaml) <br>
- [TAO Deploy evaluation specification template](references/spec_template_deploy_evaluate.yaml) <br>
- [TAO Deploy inference specification template](references/spec_template_deploy_inference.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Code, Files] <br>
**Output Format:** [Markdown guidance with Python specification overrides and YAML specification templates; workflow artifacts include PyTorch checkpoints, ONNX files, and TensorRT engines.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Data-source overrides are mandatory for each action; local Docker image inputs must use extracted class-root folders. Training requires a writable dataset.root_dir. Downstream actions resolve the intended epoch checkpoint from the parent job; the latest checkpoint symlink is used only when explicitly requested.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Checks whether the skill is safe to use. | `security` (100%) |
| Correctness | Checks whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Checks whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Checks whether the skill helped complete the task, equally weighting goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Checks whether execution avoided wasted tool calls and token usage, equally weighting tool-call productivity and token efficiency. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Signals present in this run

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire id, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparison definitions

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is diagnostic evidence and does not override this gate.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- Positive-case skill routing is scored under Discoverability. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision for threshold-adjacent values so the displayed band matches the verdict. Uplift is derived from displayed scores in percentage points.
- Shared-source comparisons use the same signals and weights in both conditions; they do not replace full dimension scores or change the publication verdict.
- Token Usage reports actual Tier 3 usage for observed agent/case pairs and both conditions. Total tokens are prompt + completion, including cached reads within prompt tokens without adding cached tokens twice. Efficiency uses (prompt - cached) + completion. Delta is with-skill minus without-skill usage; Change is 100 * (with - without) / without, so negative means fewer tokens. Coverage records observed runs and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 94.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 40.0% → 100.0% (+60.0 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 94.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.7% → 88.6% (-4.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
