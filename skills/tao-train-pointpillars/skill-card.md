## Description: <br>
PointPillars for 3D object detection from LiDAR point clouds. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to configure and run NVIDIA TAO PointPillars dataset conversion, training, evaluation, inference, export, pruning, and retraining for LiDAR-based autonomous-driving and robotics applications. It routes eligible training workflows through AutoML by default and provides separate guidance for TAO Deploy TensorRT actions. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [model encryption key]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [TAO Deploy PointPillars](references/tao-deploy-pointpillars.md) <br>
- [Model metadata and AutoML enablement](references/skill_info.yaml) <br>
- [Packaged action schema manifest](schemas/manifest.json) <br>
- [Training specification template](references/spec_template_train.yaml) <br>
- [Dataset conversion specification template](references/spec_template_dataset_convert.yaml) <br>
- [Evaluation specification template](references/spec_template_evaluate.yaml) <br>
- [Export specification template](references/spec_template_export.yaml) <br>
- [Inference specification template](references/spec_template_inference.yaml) <br>
- [Pruning specification template](references/spec_template_prune.yaml) <br>
- [Retraining specification template](references/spec_template_retrain.yaml) <br>
- [TensorRT engine generation specification template](references/spec_template_deploy_gen_trt_engine.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Files] <br>
**Output Format:** [Markdown guidance with command examples and YAML specification overrides] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Workflow artifacts include converted dataset metadata, training checkpoints, evaluation results, ONNX exports, pruned models, and deploy-only TensorRT engines. Verify status files and expected artifacts rather than relying solely on container exit codes or PASS footers; verify pruned models are nonempty before retraining.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Security:** Is it safe to use? Scored entirely from `security` (100%).
- **Correctness:** Is the answer correct? Scored entirely from `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution` (100%).
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight combination of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; it does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate.

### Signals
- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier and does not score routing.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency.

### Usage and comparisons
Token Usage reports total prompt plus completion tokens, including cached reads without adding cached tokens twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case coverage and is never estimated. Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or alter the publication verdict. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 94.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 93.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.1% → 86.0% (-6.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
