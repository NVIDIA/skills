## Description: <br>
Domain-adapts public DINOv3 ViT backbones on unlabeled images through continual self-supervised pre-training with teacher-student self-distillation and converts the EMA teacher into a timm-format backbone for downstream tasks. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to continue self-supervised training of DINOv3 backbones on unlabeled domain images, evaluate candidate teacher checkpoints for downstream tasks, and convert, export, or run inference with a selected checkpoint. <br>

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
- [DINOv3 method and configuration](references/dinov3-method.md) <br>
- [DINOv3 tuning and evaluation](references/dinov3-recipes.md) <br>
- [AutoML skill information](references/skill_info.yaml) <br>
- [Training specification template](references/spec_template_train.yaml) <br>
- [High-resolution training specification template](references/spec_template_train_highres.yaml) <br>
- [Conversion specification template](references/spec_template_convert.yaml) <br>
- [Export specification template](references/spec_template_export.yaml) <br>
- [Inference specification template](references/spec_template_inference.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files] <br>
**Output Format:** [Docker shell commands, YAML action specifications, and training, conversion, export, or inference artifacts] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Training writes full, stripped teacher, and student checkpoints; conversion produces a timm-format backbone. Inference requires a stripped teacher checkpoint. Conversion, export, and inference specifications must preserve the training-time backbone configuration, including rope_theta.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the execution avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability instead.
- `accuracy` (Accuracy): measures final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate.

N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Positive-case skill routing belongs to Discoverability; a negative case without a routing target is N/A. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage totals count prompt plus completion tokens, with cached prompt reads included once. Efficiency uses `(prompt - cached) + completion`. Token change is `100 * (with - without) / without`; a negative change means fewer tokens. Coverage is observed, never estimated.

Tier 1 LLM analysis used `openai/openai/gpt-5.2` through the openai adapter, revision `2.13.5`, for mcp_tool_poisoning, semantic_developer_intent, semantic_quality_policy, semantic_security_discovery, and meta_analyzer. Provider was not recorded; determinism was nondeterministic / provider_defaults, with temperature, seed, and reasoning effort not set or forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 96.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 30.0% → 100.0% (+70.0 points) |
| Discoverability | 87.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 12.5% → 100.0% (+87.5 points) |
| Efficiency | 94.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.9% → 88.6% (-4.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
