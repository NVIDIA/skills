## Description: <br>
Guides operators using DOCA Pipeline Language (DPL) Developer Tools to inspect runtime state, debug packet flow, modify runtime configuration, manage P4Runtime control planes, and build custom controller applications for DPL programs on BlueField DPUs. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers and engineers use this skill to inspect and debug loaded DPL programs, manage runtime configuration and P4Runtime control planes, and develop custom controller applications on BlueField DPUs. It assumes a running DPL Runtime Service and routes installation, version questions, DPL program authoring/compilation/deployment, and hardware or firmware changes to the appropriate related skills. <br>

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
- [DOCA Pipeline Language Developer Tools — Capabilities](CAPABILITIES.md) <br>
- [DPL Developer Tools Task Workflows](TASKS.md) <br>
- [Public DOCA Documentation Entry Points](../../foundations/doca-public-knowledge-map/SKILL.md) <br>
- [Skill Benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Configuration instructions, Shell commands] <br>
**Output Format:** [Markdown guidance with documented commands and prerequisite checks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Host checks are executed only after confirmation that the agent is on the user's DOCA host; otherwise commands are supplied for the user to run and unobserved state remains unknown. DPL Admin changes require clean inspection first. Tool symbols and commands must be grounded in companion guidance, the public guide, or installed tool help; the skill does not ship scripts, parsers, or pre-baked output.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (3 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying evaluation signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: final-answer correctness against the reference answer.
- `skill_execution`: whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: whether the user's goal was achieved.
- `behavior_check`: whether expected workflow behavior was followed.
- `skill_efficiency`: tool-call productivity; this is a legacy wire identifier, not a routing measure.
- `token_efficiency`: actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate. The report provides an Overall score but does not specify its aggregation formula.

Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual observed Tier 3 tokens for both conditions. Total tokens are prompt + completion, with cached reads included in prompt and not added twice. Efficiency instead uses (prompt - cached) + completion. Delta is with-skill minus without-skill tokens; Change is 100 * (with - without) / without, so negative values mean fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 91.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 88.0% → 100.0% (+12.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 51.7% → 80.0% (+28.3 points) |
| Efficiency | 81.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 82.7% → 89.7% (+7.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
