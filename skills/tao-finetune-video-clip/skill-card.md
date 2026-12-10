## Description: <br>
InternVideo2-CLIP L14 (TAO video_clip) supports video-text retrieval, zero-shot classification, embedding extraction, LoRA fine-tuning, ONNX export, and TensorRT deployment. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to train, evaluate, and run inference with TAO Video-CLIP, including video-text retrieval and embedding workflows, then export trained models to ONNX and deploy them with TensorRT. <br>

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
- [TAO Video-CLIP container and action configuration](references/skill_info.yaml) <br>
- [TAO Deploy Video-CLIP workflow](references/tao-deploy-video-clip.md) <br>
- [TAO Deploy container and action configuration](references/tao-deploy-video-clip.skill_info.yaml) <br>
- [Training specification template](references/spec_template_train.yaml) <br>
- [Evaluation specification template](references/spec_template_evaluate.yaml) <br>
- [Inference specification template](references/spec_template_inference.yaml) <br>
- [Export specification template](references/spec_template_export.yaml) <br>
- [TensorRT engine generation specification template](references/spec_template_gen_trt_engine.yaml) <br>
- [TensorRT evaluation specification template](references/spec_template_deploy_evaluate.yaml) <br>
- [TensorRT inference specification template](references/spec_template_deploy_inference.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files] <br>
**Output Format:** [Markdown with Bash and YAML code blocks; workflow artifacts include trained checkpoints, HDF5 embeddings, ONNX models, YAML configuration sidecars, tokenizer directories, and TensorRT engines.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Preserve the exported ONNX model together with its matching configuration and tokenizer sidecars; TensorRT engine generation copies the sidecars beside the engine. Merge LoRA weights before export when checkpoints contain LoRA keys.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
3 evaluation tasks (3 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Security:** Is it safe to use? Scored entirely by `security`.
- **Correctness:** Is the answer correct? Scored entirely by `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely by `skill_execution`; not applicable to a no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The aggregate score displayed in the benchmark; its aggregation formula is not specified. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override this gate.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Checks tool-call productivity; this is the legacy wire identifier, not a routing score.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether expected workflow behavior was followed.
- `token_efficiency`: Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage measures

With-skill and without-skill token totals are prompt plus completion tokens; prompt totals include cached reads, which are not added twice. Delta is with-skill minus without-skill usage. Change is `100 * (with - without) / without`; negative means fewer tokens. Coverage records observed attempts for each condition and is never estimated. N/A comparisons state their reason in the coverage column. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 95.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 26.7% → 100.0% (+73.3 points) |
| Discoverability | 86.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 9.5% → 96.7% (+87.2 points) |
| Efficiency | 94.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.9% → 88.4% (-4.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md metadata.version frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
