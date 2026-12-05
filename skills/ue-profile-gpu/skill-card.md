## Description: <br>
Measure and investigate Unreal Engine GPU cost, regressions and hitches. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache-2.0 <br>
## Use Case: <br>
Developers and graphics engineers use this skill to measure Unreal Engine GPU pass costs, investigate regressions and hitches, and analyze saved ProfileGPU logs or UTrace files. They use the bundled Nsight Graphics workflow for shader register pressure, occupancy, capture troubleshooting, and deeper GPU diagnosis. <br>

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
- [Nsight workflow for Unreal Engine](references/nsight-for-unreal.md) <br>
- [Nsight CLI reference](references/nsight-cli.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Files, Shell commands, Configuration instructions] <br>
**Output Format:** [JSON results, Markdown timing summaries, profiling logs, UTrace captures, and CSV exports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Existing ProfileGPU log parsing prints to stdout without generating files. Capture and UTrace analysis preserve artifacts and diagnostics; UTrace stdout uses schema_version 1. Timing interpretation keeps GPU queues separate and distinguishes inclusive from exclusive costs.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Is it safe to use? Scored using `security` (100%).
- **Correctness:** Is the answer correct? Scored using `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored using `skill_execution` (100%). It is not applicable to a no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. A negative case without a routing target is N/A; N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an Overall score and gates its verdict on every configured dimension passing for at least one supported agent. The supplied methodology does not specify the Overall score aggregation formula.

### Signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison conventions

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. Lift is diagnostic and does not override the overall verdict gate. The 50% attempt pass threshold is a separate per-task gate.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision near thresholds; uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights for both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage totals are prompt + completion, with cached reads already included in prompt tokens. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so a negative change means fewer tokens. Coverage records observed cases rather than estimates. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 91.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 93.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 68.1% → 84.7% (+16.6 points) |
| Efficiency | 78.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.9% → 89.5% (-0.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
