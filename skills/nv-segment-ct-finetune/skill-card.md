## Description: <br>
Runs standard or fixed-channel softmax finetuning of NV-Segment-CT VISTA3D on labeled CT NIfTI datasets, with optional MLflow tracking and checkpoint evidence. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and medical-imaging engineers use this skill for smoke checks and dataset finetuning of NV-Segment-CT VISTA3D, including standard or fixed-channel softmax training, optional MLflow tracking, and checkpoint evidence review. It is not for clinical validation, clinical deployment, clinical interpretation, autonomous diagnosis, or regulatory submission. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key, Other [Basic auth], Other [client certificate]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Task06 reference details, output-field definitions, and manual bundle setup](references/task06-and-results.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Configuration instructions, Shell commands, Analysis] <br>
**Output Format:** [PyTorch checkpoints, schema-checked JSON evidence, generated JSON configurations, training and evaluation logs, and optional MLflow tracking records] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Manifest outputs are finetuned_ckpt and result_json. The wrapper writes output.json with workflow-dependent validation metrics, checkpoint recommendations, checkpoint-comparison evidence, and runtime diagnostics. Standard runs can record original-spacing formal pre/post Dice; softmax runs record training validation trajectories and require separate task-specific evaluation before quality claims. Smoke mode checks workflow wiring and runtime compatibility, not segmentation quality.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (4 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

- **Overall:** The report records an aggregate score and an overall publication gate. Its aggregate-score formula is not specified. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override that gate.
- **Security:** Whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution`. This dimension is not applicable to a no-skill baseline.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether the workflow avoided wasted tool calls and token usage; `skill_efficiency` (50%) plus `token_efficiency` (50%). Routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying signals

- `security` — Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` — Checks final-answer correctness against the reference answer.
- `skill_execution` — Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` — Checks whether the user's goal was achieved.
- `behavior_check` — Checks adherence to the expected workflow behavior.
- `skill_efficiency` — Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `token_efficiency` — Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Comparisons, token measures, and thresholds

Baseline means the same task attempted without the target skill. Uplift is the skill-assisted score minus the baseline score in percentage points, derived from displayed scores. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the reported Efficiency comparison.

Token Usage reports actual Tier 3 prompt-plus-completion token counts for each condition, their difference, percentage change, and observed coverage. Prompt counts include cached reads; cached tokens are not added twice. Change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage is never estimated.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL. The 50% attempt-pass threshold is a separate per-task gate. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 93.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 95.0% → 95.0% (±0.0 points) |
| Discoverability | 92.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 66.3% → 82.9% (+16.6 points) |
| Efficiency | 95.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.5% → 91.2% (+7.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
