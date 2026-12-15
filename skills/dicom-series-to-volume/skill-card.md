## Description: <br>
Used for DICOM to NIfTI conversion with a JSON geometry and header report, synthetic CT fixture generation, or affine orientation tests for engineering verification only. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to convert a single CT DICOM series into a HU-scaled NIfTI volume and inspect geometry, orientation, and header evidence, or to generate synthetic fixtures and run orientation regression tests. It is for engineering verification, not clinical deployment, autonomous diagnosis, regulatory submission, or production inference. <br>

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
- [Skill instructions and output checks](SKILL.md) <br>
- [Runtime manifest and validation gates](skill_manifest.yaml) <br>
- [Output schema](validators/output_schema.json) <br>
- [Orientation regression tests](tests/test_orientation_regression.py) <br>
- [Evaluation task definitions](evals/evals.json) <br>
- [Skill Benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Structured geometry and header reports, Synthetic CT fixtures] <br>
**Output Format:** [HU-scaled NIfTI volume (.nii.gz), JSON on stdout, and synthetic DICOM (.dcm) fixture files] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The converter reports shape, spacing, affine, axis codes, slice count, HU range, and selected DICOM metadata without reorienting voxels. Before reporting success, require CT modality, single_series=true, inconsistent_shape=false, and a written volume at output.path; a zero exit code alone is insufficient. Keep dicom_metadata private. Run fixture generation only in a disposable copy because it replaces fixture .dcm files.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (1 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the final answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |
| Overall | Aggregate result displayed in Results at a Glance; the verdict passes only when every configured dimension passes for at least one supported agent. | Lift is diagnostic and does not override the dimension gate. |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: tool-call productivity; this is a legacy wire identifier, not a routing score.
- `accuracy`: final-answer correctness against the reference answer.
- `goal_accuracy`: whether the user's goal was achieved.
- `behavior_check`: whether expected workflow behavior was followed.
- `token_efficiency`: actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token-usage measures

With skill and Without skill are actual Tier 3 execution token totals for each observed agent/case pair. Prompt tokens include cached reads, so total usage is `prompt + completion`, without adding cached reads twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 86.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 90.0% → 90.0% (±0.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 56.3% → 56.3% (±0.0 points) |
| Efficiency | 95.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.3% → 90.9% (-0.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
