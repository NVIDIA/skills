## Description: <br>
Guides BlueField-4 day-1 BMC-driven bring-up, including OS installation, PLDM platform-firmware updates, verification, and troubleshooting, with potentially irreversible hardware operations governed by doca-hardware-safety and action-specific user confirmation. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers, engineers, and hardware operators use this skill to bring a bare BlueField-4 to an installed Grace OS with target firmware through documented BMC-driven workflows, and to diagnose installation or activation failures. Mutating operations require maintenance planning, rollback provisions, and explicit confirmation for each action; BF3 bring-up, application launch, and library APIs are outside its scope. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [BMC username/password]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [BF4 bring-up capabilities](CAPABILITIES.md) <br>
- [BF4 deployment workflows](TASKS.md) <br>
- [Deployment details](references/details.md) <br>
- [Hardware-change safety policy](../doca-hardware-safety/SKILL.md) <br>
- [Public documentation and release-note entry points](../doca-public-knowledge-map/SKILL.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Analysis] <br>
**Output Format:** [Text guidance with commands and verification steps] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Before each mutating action, show the exact command and blast radius and obtain explicit confirmation; never print real passwords, invent credentials, or chain destructive steps.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
3 evaluation tasks (2 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Reported dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and supplies 50% of Efficiency.

### Interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The separate per-task attempt pass threshold is 50%.

N/A sources are omitted and remaining weights are renormalized; affected dimensions are marked partial. Positive-case routing belongs to Discoverability; a negative case without a routing target is N/A. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 prompt plus completion tokens, including cached reads without counting them twice. Efficiency instead uses `(prompt - cached) + completion`. Token Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 93.3% → 93.3% (±0.0 points) |
| Discoverability | 92.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 82.0% → 86.1% (+4.1 points) |
| Efficiency | 77.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 82.8% → 85.6% (+2.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
