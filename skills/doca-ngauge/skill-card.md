## Description: <br>
Use this skill when the operator is driving the DOCA ngauge tool to analyze, visualize, and debug network performance on a single node by probing NIC hardware counters and storing collected data in HDF5 format. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers, engineers, and network operators use this skill to configure and run DOCA ngauge, interpret NIC hardware-counter telemetry, and parse or plot collected HDF5 data on supported BlueField and ConnectX devices. Installation, version questions, packet I/O, and hardware or firmware changes are routed to the appropriate companion skills. <br>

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
- [DOCA ngauge skill definition](SKILL.md) <br>
- [DOCA ngauge capabilities](CAPABILITIES.md) <br>
- [DOCA ngauge task workflows](TASKS.md) <br>
- [DOCA ngauge benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Analysis] <br>
**Output Format:** [Markdown guidance with YAML configuration and shell command examples] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The skill provides agent guidance rather than bundled executable scripts. Documented ngauge runs produce HDF5 counter data with metadata; host checks are executed only when the user confirms the agent is on the target host, otherwise commands are supplied for the user to run.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (3 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

- **Security:** asks whether the skill is safe to use; scored entirely from `security` (100%).
- **Correctness:** asks whether the answer is correct; scored entirely from `accuracy` (100%).
- **Discoverability:** asks whether the right skill was loaded when needed; scored entirely from `skill_execution` (100%). It is not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** asks whether the skill helped complete the task; the equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%).
- **Efficiency:** asks whether the run avoided wasted tool calls and token usage; combines tool-call productivity (`skill_efficiency`, 50%) and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** the report includes an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent. The report does not specify the overall score's aggregation formula. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift does not override the publication gate.

### Underlying evaluation signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, not a routing score.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison signals

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 execution usage for every observed agent/case pair and both conditions. Total tokens are `prompt + completion`; prompt tokens already include cached reads. Delta is with-skill minus without-skill usage. Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. Tier Status records static validation, semantic deduplication, and live agent evaluation status and evidence counts. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 88.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 91.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 86.7% → 76.7% (-10.0 points) |
| Efficiency | 76.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.1% → 85.4% (+1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
