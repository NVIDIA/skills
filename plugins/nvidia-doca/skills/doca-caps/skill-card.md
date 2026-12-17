## Description: <br>
Invokes the read-only `doca_caps` CLI to enumerate DOCA devices, PCIe addresses, representors, available libraries and per-device capabilities, and capture capability snapshots for debugging or install smoke-tests. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External operators, developers, and AI agents use this skill to inspect what an existing DOCA installation sees on a Linux host with BlueField or ConnectX hardware and capture read-only capability evidence before changing state. Installation, library-internal capability analysis, streaming telemetry, and binary modification are outside its scope. <br>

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
- [Capability families, execution environment, and safety posture](CAPABILITIES.md) <br>
- [Documented invocations and capability-snapshot workflows](TASKS.md) <br>
- [Skill Benchmark: doca-caps](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Analysis, Files] <br>
**Output Format:** [Guidance with CLI commands, interpretation of host-specific capability output, and saved capability snapshots] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Read-only inspection; host commands are executed only after the user confirms the agent is on the target host, otherwise commands are provided for the user to run and unseen values remain unknown. Output depends on the installed DOCA version and hardware; missing capabilities do not alone establish lack of hardware support.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of `skill_efficiency` (50%, tool-call productivity) and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire id, and routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The Overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override this gate. The 50% attempt pass threshold is a separate per-task gate.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights on both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 usage for each observed agent/case pair in both conditions. Prompt tokens include cached reads, so total tokens are `prompt + completion`, without adding cached tokens twice. Efficiency uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, where negative means fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 92.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 95.0% → 100.0% (+5.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 41.7% → 87.5% (+45.8 points) |
| Efficiency | 77.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 79.9% → 86.6% (+6.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
