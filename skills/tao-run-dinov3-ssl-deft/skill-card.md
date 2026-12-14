## Description: <br>
Run iterative DINOv3 SSL DEFT data selection and retraining from an unlabeled pool, using GRIT or multi-task weakness and fixed-encoder retrieval. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to prepare, approve, launch, and monitor iterative DINOv3 self-supervised data selection and retraining with NVIDIA TAO Data Services. It targets active-learning-style mining rather than ordinary pretraining, fine-tuning, or supervised AOI/PAS DEFT workflows. <br>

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
- [Customer Adapter Contracts](references/adapter-contracts.md) <br>
- [DINOv3 SSL DEFT Architecture](references/architecture.md) <br>
- [TAO Container Integration](references/tao-container-integration.md) <br>
- [Skill Information and Path Contract](references/skill_info.yaml) <br>
- [Customer DINOv3 Evaluation Metrics Schema](references/metrics.schema.json) <br>
- [Stage Request Schema](references/stage-request.schema.json) <br>
- [Workflow Schema](references/workflow.schema.json) <br>
- [Skill Benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Files, Analysis] <br>
**Output Format:** [Markdown guidance and lifecycle commands, YAML workflow configuration, and controller-generated JSON/JSONL state, manifests, logs, and reports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The skill prepares and approves inputs; the packaged Data Services controller owns orchestration and durable state. Launch requires approval of the six-item contract. Monitoring continues to a terminal result and reports stage/round transitions, mining yield, metrics, retries, failures, and the final stop reason.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (4 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Whether the skill is safe to use; `security` supplies 100% of the dimension. |
| Correctness | Whether the answer is correct; `accuracy` supplies 100% of the dimension. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` supplies 100% of the dimension. This dimension is not applicable to the no-skill baseline. |
| Effectiveness | Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Whether the workflow avoided wasted tool calls and token usage; `skill_efficiency` (tool-call productivity, 50%) plus `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. |
| Overall | The benchmark's aggregate score, with a publication gate requiring every configured dimension to pass for at least one supported agent. Overall Tier 3 lift is diagnostic and does not override this gate. |

### Underlying evaluation signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion token usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency.

### Thresholds and comparison signals

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions; they do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 prompt plus completion tokens, with cached reads already included in prompt tokens and not added twice. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, so negative means fewer tokens. Coverage records observed attempts and is never estimated. The token-only Efficiency comparison is distinct from the full Efficiency dimension because evaluator sources differ. Tier Status records validator/finding counts for static validation and semantic deduplication, and agent/task counts for live evaluation. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 93.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 40.0% → 100.0% (+60.0 points) |
| Discoverability | 78.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 17.6% → 95.3% (+77.7 points) |
| Efficiency | 93.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.6% → 86.4% (-6.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
