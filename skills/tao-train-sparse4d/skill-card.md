## Description: <br>
Prepare calibrated multi-camera data and train, evaluate, run inference, export, or quantize TAO Sparse4D 3D detection and tracking models, including 2D-to-3D geometric distillation with released LTT weights. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to adapt Sparse4D models for temporal multi-camera 3D detection and tracking, from calibrated data preparation through training, evaluation, inference, export, and quantization. It also supports geometric distillation using released LTT weights and prepared supervision caches. <br>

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
- [Action contract](references/skill_info.yaml) <br>
- [Local conversion and artifact checks](references/local_docker_conversion.md) <br>
- [Geometric distillation](references/geometric_distillation.md) <br>
- [Geometric-distillation training fragment](references/geometric_distillation_train.yaml) <br>
- [Checkpoint and output resolution](references/spec_param_inference.md) <br>
- [Dataset conversion specification template](references/spec_template_dataset_convert.yaml) <br>
- [Training specification template](references/spec_template_train.yaml) <br>
- [Evaluation specification template](references/spec_template_evaluate.yaml) <br>
- [Inference specification template](references/spec_template_inference.yaml) <br>
- [Export specification template](references/spec_template_export.yaml) <br>
- [Quantization specification template](references/spec_template_quantize.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Files, Analysis] <br>
**Output Format:** [Nested YAML experiment specifications, runtime commands, action-specific artifacts, and artifact-verification and metric reports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Action-dependent outputs include converted data, model checkpoints, inference results, ONNX exports, and quantized models; availability depends on the selected runtime and backend. A successful process or short training run is a smoke result, not evidence of improved 3D accuracy.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
7 evaluation tasks (7 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Is it safe to use? Scored entirely from `security` (100%).
- **Correctness:** Is the answer correct? Scored entirely from `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution` (100%); not applicable to the no-skill baseline.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, recorded as `skill_efficiency` (50%), and `token_efficiency` (50%). Routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an Overall score and gates its Overall verdict on every configured dimension passing for at least one supported agent. Lift is diagnostic and does not override that gate; the report does not specify a separate Overall score aggregation formula.

### Signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): Measures final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Measures whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Measures whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Thresholds and comparison signals

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less; intermediate values are NEUTRAL. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual prompt plus completion tokens, including cached reads within prompt tokens without adding them twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. Tier Status records validator counts, finding counts, and live agent/task coverage.

Tier 1 semantic analyzers used `openai/openai/gpt-5.2`, revision `2.13.5`, with nondeterministic provider defaults; temperature and reasoning effort were not set, and seed was unset. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 86.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 31.4% → 100.0% (+68.6 points) |
| Discoverability | 83.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 22.7% → 57.2% (+34.5 points) |
| Efficiency | 93.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.6% → 86.1% (-6.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.2.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
