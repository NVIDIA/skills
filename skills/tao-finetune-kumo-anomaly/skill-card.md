## Description: <br>
Diffusion-based anomaly detection and fine-tuning for multivariate time series. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to run Kumo-Anomaly inference on multivariate time series, fine-tune the model on normal-behavior data, and configure hyperparameter optimization for fine-tuning or labeled inference. <br>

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
- [AutoML guidance](references/automl.md) <br>
- [Skill configuration](references/skill_info.yaml) <br>
- [Inference HPO specification template](references/spec_template_inference_hpo.yaml) <br>
- [Training specification template](references/spec_template_train.yaml) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Shell commands, Configuration instructions, Files, Analysis] <br>
**Output Format:** [Python and shell examples, YAML configuration, pandas DataFrames and CSV inference results, PyTorch checkpoints, JSON training metrics, and optional PDF reports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Inference appends Anomaly (0/1) and MAE columns to the original data. Fine-tuning produces best and final checkpoints, scalar and per-epoch metrics, and the training configuration. PDF reporting is enabled by setting report_path.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Overall:** The overall verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override this gate. The benchmark also reports an Overall percentage, without specifying its aggregation formula.
- **Security:** Whether the skill is safe to use; scored by `security` (100%).
- **Correctness:** Whether the answer is correct; scored by `accuracy` (100%).
- **Discoverability:** Whether the right skill was loaded when needed; scored by `skill_execution` (100%). It is not applicable to the no-skill baseline because no skill is installed to discover.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether the workflow avoided wasted tool calls and token usage; `skill_efficiency` (50%) plus `token_efficiency` (50%). N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Positive-case routing belongs to Discoverability, not Efficiency; a negative case without a routing target is N/A.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; the wire identifier is retained for backward compatibility and does not represent routing quality.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Comparisons, usage, and thresholds

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision near thresholds; uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the Efficiency comparison because the full dimension scores use different evaluator sources.

Token Usage reports actual Tier 3 execution usage for each observed agent/case pair in both conditions. Total tokens are `prompt + completion`; prompt includes cached reads, which are not added twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed runs and is never estimated.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 97.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 94.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.6% → 88.7% (-3.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.2.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
