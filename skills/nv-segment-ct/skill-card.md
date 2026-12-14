## Description: <br>
Runs NV-Segment-CT VISTA3D segmentation on CT NIfTI volumes and records label-map evidence. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to run the official NV-Segment-CT VISTA3D pipeline on CT NIfTI volumes and collect label maps and structured engineering evidence for verification in research and development environments. It is not for clinical interpretation, production deployment, autonomous diagnosis, regulatory submission, or non-CT modalities. <br>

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
- [Skill manifest](skill_manifest.yaml) <br>
- [Output schema](validators/output_schema.json) <br>
- [Skill Benchmark: nv-segment-ct](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis] <br>
**Output Format:** [NIfTI segmentation label map and JSON run evidence] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Outputs are kept under a caller-provided run directory. JSON evidence records input geometry, mask path, observed and unexpected label IDs, per-class voxel counts and physical volumes, runtime, model identity, and fixed artifact checks for mask shape, affine agreement, label set, foreground count, and class-volume bounds. A ground-truth path can be recorded, but the wrapper does not compute Dice; anatomy plausibility and optional Dice/IoU checks belong to the paired verifier. Schema-valid output can still be semantically empty.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (1 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Checks whether the skill is safe to use. | `security` (100%) |
| Correctness | Checks whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Checks whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Checks whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Checks whether the workflow avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |
| Overall | Aggregate result shown in Results at a Glance; the benchmark does not specify an aggregation formula for its numerical score. The overall verdict requires every configured dimension to pass for at least one supported agent. | Lift is diagnostic and does not override the verdict gate. |

### Underlying evaluation signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire ID, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison definitions

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Baseline means the same task attempted without the target skill. Uplift is measured in percentage points from the displayed scores. Shared-source comparisons use identical signals and weights in both conditions and do not replace the full dimension scores or change the publication verdict. Discoverability is not applicable to a no-skill baseline. Only Token Efficiency is comparable in the Efficiency shared-source comparison.

### Token usage measures

With skill and Without skill report actual observed Tier 3 token totals for each agent/case pair and condition. Prompt tokens include cached reads, so total tokens are `prompt + completion`, without adding cached tokens again. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage. Change is `100 * (with - without) / without`; a negative value means fewer tokens. Coverage reports observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 50.0% → 100.0% (+50.0 points) |
| Correctness | 90.0% → 90.0% (±0.0 points) |
| Discoverability | 85.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 50.0% → 50.0% (±0.0 points) |
| Efficiency | 96.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.8% → 92.0% (+1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
