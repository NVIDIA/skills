## Description: <br>
Run a binary industrial-inspection DEFT loop with TAO RT-DETR: measure on frozen KPI/test roles, mine gap-similar real and clean images with SigLIP, accumulate admitted COCO data, retrain from one base checkpoint, and select by KPI AP50. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill for iterative binary industrial AOI defect detection with TAO RT-DETR, coordinating gap analysis, real-data retrieval, cumulative training data admission, retraining, and KPI-only checkpoint selection. Optional AnomalyGenNext synthesis has separate preparation, generation, and admission gates; generic multiclass object detection is outside scope. <br>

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
- [Defaults](references/defaults.md) <br>
- [Data contract](references/data-contract.md) <br>
- [Source manifest](references/source-manifest.md) <br>
- [Preflight](references/preflight.md) <br>
- [Pipeline](references/pipeline.md) <br>
- [Scripts and agents](references/scripts-and-agents.md) <br>
- [Gap routing](references/gap-routing.md) <br>
- [TAO analyze gaps OD map](references/tao-analyze-gaps-od-map.md) <br>
- [Training policy](references/training-policy.md) <br>
- [AnomalyGen pool](references/anomalygen-pool.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Configuration instructions, Shell commands, Analysis] <br>
**Output Format:** [Nested YAML action specifications, JSON manifests and COCO datasets, JSONL workflow logs, Parquet retrieval and gap artifacts, NumPy admission indexes, and selected model checkpoints] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Stage completion verifies and hashes named artifacts, atomically updates workflow state, and appends durable history; native backends remain authoritative for live job state. Checkpoint selection uses KPI val_mAP50 only, with test results restricted to reporting.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether expected workflow behavior was followed.
- `skill_efficiency`: measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency`: measures actual uncached prompt plus completion usage and supplies 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate.

Positive-case routing is scored under Discoverability. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use identical signals and weights across conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports prompt plus completion tokens, including cached prompt reads without adding them twice. Efficiency uses `(prompt - cached) + completion`. Token Change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage records observed agent/case pairs and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 83.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 75.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 10.0% → 50.0% (+40.0 points) |
| Efficiency | 92.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.3% → 84.8% (-7.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
