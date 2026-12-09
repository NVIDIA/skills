## Description: <br>
Standard single-step train/eval/export workflow for any TAO model. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to train a TAO model on a labeled dataset, optionally evaluate it, and optionally export it. It coordinates model-specific actions and platform intake; users requesting a plain training run can disable model-level AutoML. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [platform- and model-specific credentials]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Workflow prerequisites](references/skill_info.yaml) <br>
- [Skill Benchmark: tao-train-single-step](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Files, Shell commands] <br>
**Output Format:** [Training workflow instructions and platform-specific runner files] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Requires user confirmation of the resolved container image before creating runner files or submitting training; evaluation depends on a resolved evaluation dataset, and export is optional on user request.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions
- **Security:** Is it safe to use? Scored using `security` (100%).
- **Correctness:** Is the answer correct? Scored using `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored using `skill_execution` (100%).
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying evaluation signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Tool-call productivity; the legacy wire identifier does not represent routing quality.
- `accuracy`: Final-answer correctness against the reference answer.
- `goal_accuracy`: Whether the user's goal was achieved.
- `behavior_check`: Whether the expected workflow behavior was followed.
- `token_efficiency`: Actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparisons
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is measured in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores.

### Token usage measures
Reported total tokens are prompt plus completion, including cached reads without counting cached tokens twice. Efficiency uses `(prompt - cached) + completion`. Token Delta compares with-skill and without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed cases in each condition and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 98.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 96.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.5% → 92.1% (+0.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
