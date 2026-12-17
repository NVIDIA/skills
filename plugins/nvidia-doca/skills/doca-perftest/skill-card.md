## Description: <br>
Use this skill to run and interpret DOCA Perftest RDMA bandwidth, message-rate, and latency benchmarks point-to-point or across a cluster, including the optional DOCA Verbs backend and GPUNetIO engine. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers and engineers use this skill to construct RDMA benchmark commands, select supported backends and traffic patterns, and diagnose unexpected DOCA Perftest results. Installation, application-level throughput, and hardware-state changes are routed to other skills. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [SSH key]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [DOCA Perftest tasks](TASKS.md) <br>
- [DOCA Perftest capabilities](CAPABILITIES.md) <br>
- [DOCA Perftest benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Analysis] <br>
**Output Format:** [Markdown with shell command examples and JSON scenario guidance] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Documentation-only bundle; host-inspecting commands require confirmation that the agent is on the user's host. Unseen host values must be stated as unknown, and hardware-touching changes are routed to the hardware-safety skill.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (4 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Overall:** The benchmark's aggregate measure; its verdict is PASS only when every configured dimension passes for at least one supported agent. Tier 3 lift is diagnostic and does not override that gate.
- **Security:** Whether the skill is safe to use; scored from `security` (100%).
- **Correctness:** Whether the final answer is correct; scored from `accuracy` (100%).
- **Discoverability:** Whether the right skill was loaded when needed; scored from `skill_execution` (100%). It is not applicable to a no-skill baseline.
- **Effectiveness:** Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether tool calls and token usage were productive; equal-weight mean of `skill_efficiency` (50%) and `token_efficiency` (50%). N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `skill_execution`: Checks selection of the expected skill, avoidance of decoys, and execution of the workflow.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks adherence to expected workflow behavior.
- `skill_efficiency`: Tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency`: Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison signals
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights without replacing full dimension scores or changing the publication verdict.

### Token-usage measures
With skill and Without skill are actual Tier 3 total token counts, calculated as prompt plus completion; cached reads are already included in prompt tokens and are not counted twice. Delta is with-skill minus without-skill usage. Change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage records observed attempts for each condition and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 85.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 81.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 90.0% → 86.7% (-3.3 points) |
| Efficiency | 60.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.2% → 85.8% (+2.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
