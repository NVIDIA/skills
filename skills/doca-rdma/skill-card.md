## Description: <br>
Guides RDMA data movement on NVIDIA BlueField and ConnectX NICs using DOCA RDMA APIs, including context lifecycle, connections, task selection, permissions, capability discovery, and troubleshooting. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers building applications that consume the DOCA RDMA library use this skill to configure, build, modify, run, test, and debug RDMA data movement between hosts and BlueField devices. It supports C/C++ consumers and other languages through thin FFI bindings to the DOCA RDMA C API. <br>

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
- [DOCA RDMA capabilities, version compatibility, errors, observability, and safety](CAPABILITIES.md) <br>
- [DOCA RDMA task workflows](TASKS.md) <br>
- [Skill Benchmark: doca-rdma](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Code, Analysis] <br>
**Output Format:** [Markdown guidance with commands and C/C++ or thin FFI code modifications] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Application deliverables must use the DOCA RDMA API and link libdoca_rdma; begin with shipped samples and make minimum-diff modifications rather than substituting raw verbs. Host-inspection commands require confirmation that the agent is on the target host; otherwise provide commands for the user and leave unobserved values unknown.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Is it safe to use? Scored entirely from `security` (100%).
- **Correctness:** Is the answer correct? Scored entirely from `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution` (100%). Discoverability is not applicable to a no-skill baseline because no installed skill exists to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The report includes an Overall score. Its verdict gate requires every configured dimension to pass for at least one supported agent; the benchmark does not specify an aggregation formula for the displayed Overall percentage.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `skill_execution`: Checks expected skill selection, decoy avoidance, and workflow execution.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether expected workflow behavior was followed.
- `skill_efficiency`: Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `token_efficiency`: Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison signals

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those thresholds; lift is diagnostic and does not override the overall verdict gate. The 50% per-task attempt pass threshold is separate from the dimension pass threshold.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, except threshold-adjacent values use additional precision to preserve the verdict band. Uplift is derived from displayed scores and expressed in percentage points. Shared-source comparisons use identical signals and weights across conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the Efficiency comparison because full dimension scores use different evaluator sources.

Token Usage reports actual Tier 3 execution tokens for every observed agent/case pair and both conditions. Total tokens are `prompt + completion`, including cached reads within prompt tokens without double-counting them. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 93.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 85.0% → 100.0% (+15.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 78.1% → 100.0% (+21.9 points) |
| Efficiency | 70.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 80.5% → 84.6% (+4.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
