## Description: <br>
Provides guidance for raw verbs inside DOCA Core, including direct QP, CQ, PD, SRQ and address-handle control, porting libibverbs code, and diagnosing raw-verbs errors when higher-level DOCA libraries do not expose the required semantic. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers building applications that consume DOCA Verbs use this skill to select the appropriate abstraction layer and configure, build, modify, run, test or debug raw-verbs applications through the public C ABI, including C/C++ and FFI bindings. Ordinary RDMA, Ethernet and timing-precise media workloads are routed to the corresponding higher-level DOCA library skill. <br>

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
- [Capabilities and raw-verbs boundaries](CAPABILITIES.md) <br>
- [DOCA Verbs task workflows](TASKS.md) <br>
- [Command appendix](references/command-appendix.md) <br>
- [Deferred topics](references/deferred-topics.md) <br>
- [Deferred verbs](references/deferred-verbs.md) <br>
- [Install guidance](references/install.md) <br>
- [Pattern overview](references/pattern-overview.md) <br>
- [Usage guidance](references/use.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Code, Shell commands, Configuration instructions] <br>
**Output Format:** [Markdown guidance with commands and code for the user's DOCA project] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Agent guidance, not a bundled application or template collection; favors minimum-diff modifications to installed DOCA samples and treats installed headers as the authoritative symbol surface. Host-inspection commands are executed only after the user confirms the agent is on the DOCA host; otherwise commands are supplied for the user to run.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`; not applicable to the no-skill baseline because no skill is installed to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying signals present in this run

- **`security` (Security):** Checks unsafe operations, secret leakage and unauthorized access.
- **`skill_execution` (Skill Execution):** Checks whether the expected skill was selected, decoys were avoided and the workflow executed.
- **`skill_efficiency` (Tool Productivity):** Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- **`accuracy` (Accuracy):** Checks final-answer correctness against the reference answer.
- **`goal_accuracy` (Goal Accuracy):** Checks whether the user's goal was achieved.
- **`behavior_check` (Behavior Check):** Checks whether expected workflow behavior was followed.
- **`token_efficiency` (Token Efficiency):** Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% per-task attempt pass threshold is a separate gate. Baseline means the same task attempted without the target skill; uplift is expressed in percentage points. Shared-source comparisons use the same signals and weights for both conditions and do not replace full dimension scores or change the publication verdict. Total execution tokens are prompt plus completion, with cached reads already included in prompt; token change is `100 * (with - without) / without`, where negative means fewer tokens. Coverage is observed rather than estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) |
| Correctness | 90.0% → 90.0% (±0.0 points) |
| Discoverability | 88.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 81.3% → 81.3% (±0.0 points) |
| Efficiency | 64.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.3% → 84.2% (-0.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
