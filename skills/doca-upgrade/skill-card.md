## Description: <br>
Guides safe DOCA upgrades, downgrades, container-tag changes, and rollback recovery by detecting installed state, reporting the version gap, and requiring explicit confirmation before a planned move. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers and infrastructure engineers use this skill to plan DOCA version changes or recover failed, partial, or accidental upgrades across host packages, BlueField BFB images, and container tags. It provides confirmation-gated guidance and delegates hardware, firmware, and reboot operations to the required safety companion. <br>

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
- [Upgrade capabilities, compatibility, errors, observability, and safety](CAPABILITIES.md) <br>
- [Upgrade and recovery workflows](TASKS.md) <br>
- [DOCA version detection and verification](../doca-version/SKILL.md) <br>
- [Hardware, firmware, and reboot safety](../doca-hardware-safety/SKILL.md) <br>
- [DOCA setup and package-source consistency](../doca-setup/SKILL.md) <br>
- [Public documentation, release notes, and Compatibility Policy routing](../doca-public-knowledge-map/SKILL.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Configuration instructions] <br>
**Output Format:** [Markdown with inline commands and shell code blocks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Planned moves stop after the version-gap report for explicit confirmation; package-changing commands are supplied for the user to run, not executed by the agent. Hardware, firmware, and reboot steps require the safety companion, and unsupported upgrade paths fail closed.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`; not applicable to a no-skill baseline.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity (`skill_efficiency`, 50%) and `token_efficiency` (50%). Positive-case routing belongs to Discoverability. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an overall score and gates the Overall verdict on every configured dimension passing for at least one supported agent. Overall Tier 3 lift is diagnostic and does not override that gate; the report does not specify an overall-score aggregation formula.

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks expected-skill selection, avoidance of decoys, and workflow execution.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks adherence to the expected workflow.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Interpretation and usage measures

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% per-task attempt pass gate is separate from dimension thresholds. Baseline is the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Scores are rounded to one decimal, with extra precision near thresholds. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 execution usage by agent, case, and condition. Total tokens are prompt plus completion, including cached reads only once. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage records observed attempts and is not estimated. Tier Status records static-validation, semantic-deduplication, and live-evaluation outcomes and evidence counts. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 93.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 85.0% → 100.0% (+15.0 points) |
| Discoverability | 93.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 56.3% → 100.0% (+43.7 points) |
| Efficiency | 74.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.1% → 87.8% (+3.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
