## Description: <br>
Use this skill to enumerate host↔DPU DOCA comch servers and connections with the read-only, single-shot doca_comm_channel_admin binary and interpret its server and connection tables. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External operators, developers, and AI agents use this skill to inventory host–DPU comch servers and connections, interpret the tool's tables, and cross-check the inventory against program-side connection state. It routes programming, installation, and channel-state changes to other skills rather than attempting them through this read-only tool. <br>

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
- [DOCA Comm Channel Admin Tool — Capabilities](CAPABILITIES.md) <br>
- [DOCA Comm Channel Admin Tool — Tasks](TASKS.md) <br>
- [Skill Benchmark: doca-comm-channel-admin](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Analysis] <br>
**Output Format:** [Guidance and commands for a read-only CLI invocation, with interpretation of ASCII SERVERS and CONNECTIONS tables] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [One inventory pass over comch-capable devices on the current side per invocation; no channel creation, reset, drain, or restart operations. Host inspection commands are run only after the user confirms the agent is on the target host; otherwise commands are supplied for the user to run and unseen values remain unknown.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`; not applicable to the no-skill baseline.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. Unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent; it does not specify an overall-score aggregation formula. Overall Tier 3 lift is diagnostic and does not override this gate.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether the expected workflow behavior was followed.
- `token_efficiency`: Uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is the difference between displayed scores in percentage points. Shared-source comparisons use identical signals and weights in both conditions and do not replace the full dimension scores or alter the publication verdict.

### Token usage measures

With skill and Without skill report actual Tier 3 execution tokens for each observed agent/case pair. Totals are prompt + completion; prompt includes cached reads, so cached tokens are not added twice. Efficiency instead uses (prompt - cached) + completion. Delta is with-skill minus without-skill usage; Change is 100 × (with - without) / without, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) |
| Correctness | 80.0% → 100.0% (+20.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 43.8% → 71.9% (+28.1 points) |
| Efficiency | 79.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 81.0% → 88.0% (+7.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
