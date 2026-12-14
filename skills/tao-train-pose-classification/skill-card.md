## Description: <br>
Pose classification using ST-GCN (Spatial Temporal Graph Convolutional Network) classifies skeleton sequences into action categories from pose-keypoint data. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to train, evaluate, export, and run inference for NVIDIA TAO skeleton-based action-classification models, with conditional conversion of raw DeepStream BodyPose JSON and default AutoML routing for supported training requests. <br>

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
- [Model metadata and AutoML configuration](references/skill_info.yaml) <br>
- [Dataset conversion specification template](references/spec_template_dataset_convert.yaml) <br>
- [Training specification template](references/spec_template_train.yaml) <br>
- [Evaluation specification template](references/spec_template_evaluate.yaml) <br>
- [Export specification template](references/spec_template_export.yaml) <br>
- [Inference specification template](references/spec_template_inference.yaml) <br>
- [Packaged action schema manifest](schemas/manifest.json) <br>
- [Skill Benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files, Analysis] <br>
**Output Format:** [Markdown guidance with shell commands and YAML specification overrides; executed workflows produce checkpoint files, evaluation metrics, ONNX exports, and inference text files.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Requires Docker and NVIDIA Container Toolkit, with at least one GPU and 8 GB or more VRAM per GPU. Dataset conversion is only for raw DeepStream BodyPose JSON; preconverted datasets skip conversion. Training defaults to AutoML when the packaged schema and template support it. AutoML ranks checkpoints by val_loss (minimize); standalone evaluation reports accuracy (maximize). Export and inference require explicit writable output file paths.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Whether the skill is safe to use; `security` contributes 100%. |
| Correctness | Whether the answer is correct; `accuracy` contributes 100%. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` contributes 100%. Not applicable to the no-skill baseline because there is no installed skill to discover. |
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%). |
| Efficiency | Whether tool calls and token usage avoided waste; tool-call productivity (`skill_efficiency`, 50%) plus `token_efficiency` (50%). Positive-case routing is measured under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. |
| Overall | The benchmark reports an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent. The report does not specify an overall score aggregation formula. |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this legacy wire identifier does not measure routing.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison signals

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the overall verdict gate. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Scores are rounded to one decimal, with additional precision near thresholds. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the verdict.

Token Usage reports prompt plus completion tokens, including cached reads in prompt tokens without adding them twice. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed case counts for each condition and is never estimated. N/A comparisons include their reason. Tier Status records validator counts and finding counts for static validation and semantic deduplication, and agent and task counts for live evaluation. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 94.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 40.0% → 100.0% (+60.0 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 93.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.7% → 87.6% (-5.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
