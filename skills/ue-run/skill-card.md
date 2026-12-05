## Description: <br>
Launch and drive Unreal Engine sessions on Windows. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to preflight, launch, inspect, and control Unreal Engine editor, Play In Editor, and standalone game sessions, and capture verified screenshots and recordings. Existing PNGs can also be compared offline using SSIM; compilation and GPU profiling belong to separate workflows. <br>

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
- [Skill Benchmark: ue-run](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Structured results, Files, Analysis] <br>
**Output Format:** [JSON or text command results, PNG screenshots, MP4 recordings, and SSIM comparison results] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Agent workflows use --json and interpret the exit code, ok, and status together. Captured PNGs and MP4s are verified before being reported; owned one-shot sessions are cleaned up unless retention is explicitly requested. SSIM comparison requires matching image dimensions without resizing, cropping, or padding. Live session operations require native Windows and a local Unreal installation; existing-PNG comparison runs offline.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition and scored signals |
|---|---|
| Security | Whether the skill is safe to use; `security` supplies 100% of the dimension. |
| Correctness | Whether the answer is correct; `accuracy` supplies 100%. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` supplies 100%. Discoverability is not applicable to a no-skill baseline because no skill is installed to discover. |
| Effectiveness | Whether the skill helped complete the task; the equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%). |
| Efficiency | Whether tool calls and token usage were productive; tool-call productivity (`skill_efficiency`, 50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Score interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the verdict gate. The 50% per-attempt pass threshold is separate from the dimension threshold. The benchmark lists an Overall score but does not specify its aggregation formula.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the Efficiency shared-source comparison.

Token Usage totals are prompt plus completion tokens, including cached reads within prompt tokens without adding them twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs and is not estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 97.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 83.3% → 100.0% (+16.7 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 58.3% → 100.0% (+41.7 points) |
| Efficiency | 89.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.1% → 92.3% (+2.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
