## Description: <br>
Provides hands-on guidance for configuring, building, modifying, running, testing, and debugging DOCA Ethernet RX and TX packet queues on BlueField DPUs or ConnectX NICs. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers building applications that consume the DOCA Ethernet library use this skill for packet-queue lifecycle management, RX-type selection, device-capability checks, packet submission, and layered troubleshooting. C and C++ are the canonical consumers, with guidance also applicable to other languages through bindings to the public C ABI. <br>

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
- [DOCA Ethernet skill definition](SKILL.md) <br>
- [DOCA Ethernet capabilities](CAPABILITIES.md) <br>
- [DOCA Ethernet task workflows](TASKS.md) <br>
- [DOCA Ethernet benchmark](BENCHMARK.md) <br>
- [DOCA version-handling rules](../doca-version/SKILL.md) <br>
- [DOCA Flow steering guidance](../doca-flow/SKILL.md) <br>
- [DOCA programming guide](../doca-programming-guide/SKILL.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Analysis, Code] <br>
**Output Format:** [Markdown guidance with commands and project-specific build or sample-modification instructions] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Configure, build, run, and test guidance starts with version verification and uses device capability queries as the runtime authority. Host inspection requires confirmation that execution is on the user's DOCA host; otherwise commands are supplied for the user to run and unseen values remain unknown. The skill ships no pre-written application source or standalone build manifests.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

- **Overall:** The Results at a Glance aggregate score is reported without a calculation formula. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override this gate.
- **Security:** Checks whether the skill is safe to use; scored entirely from `security` (100%).
- **Correctness:** Checks whether the answer is correct; scored entirely from `accuracy` (100%).
- **Discoverability:** Checks whether the right skill was loaded when needed; scored entirely from `skill_execution` (100%). It is not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Checks task completion using the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks avoidance of wasted tool calls and token usage using `skill_efficiency` (50%) and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying evaluation signals

- `security` (Security): Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency.

### Scoring and comparison interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is the difference between displayed scores in percentage points. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage measures

With skill and Without skill report actual Tier 3 prompt plus completion tokens, including cached reads without counting cached tokens twice. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts for each condition and is never estimated. These totals differ from the uncached-token basis used for Efficiency. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 87.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 85.0% → 100.0% (+15.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 50.0% → 75.0% (+25.0 points) |
| Efficiency | 68.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 77.0% → 83.1% (+6.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
