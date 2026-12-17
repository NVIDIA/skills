## Description: <br>
Guides hands-on host-side DOCA PCC work to load and parameterize custom DPACC-compiled congestion-control algorithms on BlueField ports, check device and firmware capabilities, and debug host-side PCC errors. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers consuming the host-side DOCA PCC library use this skill to configure, build, modify, run, test, and debug custom congestion-control deployments on BlueField ports carrying RDMA / RoCE traffic. DPA-side algorithm-body design, factory firmware PCC, counter-tool usage, and RDMA traffic setup are outside its scope. <br>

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
- [DOCA PCC skill definition](SKILL.md) <br>
- [Host-side PCC capabilities and safety policy](CAPABILITIES.md) <br>
- [PCC configuration, build, modification, execution, testing, and debugging workflows](TASKS.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Code, Analysis] <br>
**Output Format:** [Markdown guidance with commands and project-specific build or modification instructions] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Routes users to installed reference applications and minimum-diff modifications rather than shipping application templates or inventing DPA-side algorithm bodies; host inspection commands are run only after the user confirms the agent is on the DOCA host, otherwise commands are supplied for the user to run and unseen values remain unknown.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition and scored signals |
|---|---|
| Security | Whether the skill is safe to use; `security` (100%). |
| Correctness | Whether the answer is correct; `accuracy` (100%). |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` (100%). |
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of goal completion, `goal_accuracy` (50%), and expected workflow adherence, `behavior_check` (50%). |
| Efficiency | Whether the skill avoided wasted tool calls and token usage; tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override this gate. The 50% attempt pass threshold is a separate per-task gate.

Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token totals are prompt + completion; prompt includes cached reads, which are not added twice. Efficiency uses (prompt - cached) + completion. Token delta is with-skill minus without-skill usage; percentage change is 100 × (with - without) / without, with negative values indicating fewer tokens. Coverage reports observed agent/case pairs and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 90.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) |
| Correctness | 95.0% → 100.0% (+5.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 68.8% → 84.4% (+15.6 points) |
| Efficiency | 71.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 81.8% → 84.8% (+3.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
