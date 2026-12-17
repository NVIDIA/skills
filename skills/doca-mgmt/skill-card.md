## Description: <br>
This skill guides hands-on DOCA Management programming for BlueField and ConnectX devices, including management contexts, capability queries, device-state changes, raw firmware command scopes, and management-specific debugging. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers and engineers building fleet-management or orchestration tools use this skill to query and modify BlueField or ConnectX device state through DOCA Management APIs and troubleshoot management-plane failures. Device-state writes require the doca-hardware-safety policy, including pre-state capture, appropriate maintenance and access safeguards, verification, and documented rollback; without documented rollback, the write must be refused. <br>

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
- [DOCA Management skill instructions](SKILL.md) <br>
- [Management capabilities, scopes, and safety overlay](CAPABILITIES.md) <br>
- [Management task workflows](TASKS.md) <br>
- [Skill Benchmark: doca-mgmt](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Configuration instructions] <br>
**Output Format:** [Guidance with API symbols, host-check commands, and references to installed samples] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Host inspection commands are executed only after the user confirms the agent is on the DOCA host; otherwise commands are provided for the user to run and unseen values remain unknown. Runtime management operations require root or equivalent device-administration privileges and an exposed firmware-control device. The skill forbids authoring management application source from documentation prose and instead directs minimum-diff changes to verified installed samples.] <br>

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
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Whether wasted tool calls and token usage were avoided; tool-call productivity, `skill_efficiency` (50%), plus `token_efficiency` (50%). |
| Overall | The benchmark reports an Overall score and gates its Overall verdict on every configured dimension passing for at least one supported agent; diagnostic lift does not override that gate. |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: final-answer correctness against the reference answer.
- `skill_execution`: whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: whether the user's goal was achieved.
- `behavior_check`: whether expected workflow behavior was followed.
- `skill_efficiency`: tool-call productivity; this is the legacy wire identifier, and positive-case routing is scored under Discoverability rather than Efficiency.
- `token_efficiency`: actual uncached prompt plus completion usage, comprising 50% of Efficiency.

### Thresholds and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage signals

Token Usage reports observed prompt plus completion tokens for each agent/case pair and condition, including cached prompt reads without adding cached tokens twice. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. The Efficiency score instead uses `(prompt - cached) + completion`. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 92.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) |
| Correctness | 95.0% → 100.0% (+5.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 55.2% → 100.0% (+44.8 points) |
| Efficiency | 65.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 77.0% → 82.8% (+5.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
