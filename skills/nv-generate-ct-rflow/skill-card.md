## Description: <br>
Generates synthetic CT volumes and anatomy label masks with NV-Generate-CTMR rflow-ct. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and medical-imaging researchers use this skill to generate synthetic CT volumes and anatomy masks, inspect anatomy labels, and preflight generation requests through wrappers around the upstream synthesis pipeline. Outputs are for synthetic research, not clinical interpretation, autonomous diagnosis, regulatory submission, or production training data without independent quality review. <br>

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
- [Field-of-view and download guidance](references/fov-and-downloads.md) <br>
- [CT mask label space](references/ct-mask-label-space.md) <br>
- [CT-from-mask input format](references/ct-from-mask-format.md) <br>
- [Fixture catalog](fixtures/README.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis] <br>
**Output Format:** [Synthetic CT volumes and label masks in NIfTI format, JSON run evidence, and an optional HTML visual summary] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Outputs are written under the caller-provided run directory. Run evidence records the upstream commit, checkpoint hashes, rendered configuration, image/mask geometry, label sets, CT HU summaries, and per-class voxel volumes. Saved paired labels may use local ordinals; output.output_label_mapping maps them to source labels. The summary.html visual card can be disabled.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Whether the skill is safe to use; `security` (100%). |
| Correctness | Whether the answer is correct; `accuracy` (100%). |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` (100%). |
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%). |
| Efficiency | Whether tool calls and token usage avoided waste; tool-call productivity (`skill_efficiency`, 50%) plus `token_efficiency` (50%). |
| Overall | The benchmark reports an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent; it does not specify an overall-score aggregation formula. |

### Underlying evaluation signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks expected-skill selection, decoy avoidance, and workflow execution.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether expected workflow behavior was followed.
- `skill_efficiency`: measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `token_efficiency`: measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Thresholds and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the overall-verdict gate. The 50% attempt pass threshold is a separate per-task gate. Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or alter the publication verdict.

### Token-usage measures

With skill and Without skill are actual Tier 3 token totals for each observed agent/case pair and condition. Prompt tokens include cached reads, so total tokens are `prompt + completion`, without adding cached tokens twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is the with-skill total minus the without-skill total; Change is `100 * (with - without) / without`, so negative values indicate fewer tokens. Coverage records observed attempts for each condition and is never estimated; unavailable comparisons include their reason in the coverage column. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 86.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 25.0% → 100.0% (+75.0 points) |
| Correctness | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 41.7% → 68.8% (+27.1 points) |
| Efficiency | 73.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 79.6% → 87.7% (+8.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
