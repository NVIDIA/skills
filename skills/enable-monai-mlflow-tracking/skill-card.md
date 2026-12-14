## Description: <br>
Adds live MLflow tracking to existing MONAI bundle training, fine-tuning, evaluation or inference and records a bundle model's inference or deployment operation as its own MLflow run, excluding arbitrary custom engines, model registration and clinical use. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to prepare additive MLflow tracking overlays for existing MONAI bundle workflows while preserving the original model, data, training logic, validation and checkpoints. Execution is a separate, caller-requested step in the bundle's supported environment; the skill does not provide clinical use or model registration. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [Other [MLflow/Databricks authentication]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Preparation](references/preparation.md) <br>
- [Training and validation](references/training-validation.md) <br>
- [Inference and deployment](references/inference-deployment.md) <br>
- [Databricks and Genie Code](references/databricks.md) <br>
- [Behavioral acceptance by mode](references/acceptance.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Files] <br>
**Output Format:** [JSON tracking overlay on stdout and, with --apply, in a new caller-selected JSON file] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Planning does not execute the model or contact MLflow. Without --apply, no files are created; with --apply, stdout and the new file contain the same overlay. Existing files are never overwritten. Overlay validity establishes preparation, not training success.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (5 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the final answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task through goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether tool calls and token usage were productive rather than wasted. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying evaluation signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the verdict gate. The 50% per-attempt pass threshold is a separate per-task gate. The benchmark reports Overall as a summary measure but does not specify its aggregation formula.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with extra precision for threshold-adjacent values; uplift uses displayed scores and is expressed in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline. Only Token Efficiency is comparable in the efficiency shared-source comparison.

Positive-case routing is scored under Discoverability. A negative case without a routing target is N/A; N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Token Usage counts prompt plus completion tokens, with cached reads already included in prompt tokens and not added twice. The Efficiency score instead uses `(prompt - cached) + completion`. Token delta is with-skill minus without-skill usage; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts rather than estimates. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 94.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 60.0% → 96.0% (+36.0 points) |
| Discoverability | 89.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 33.3% → 90.0% (+56.7 points) |
| Efficiency | 95.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.9% → 91.5% (-1.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
