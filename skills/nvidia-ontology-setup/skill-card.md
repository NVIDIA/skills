## Description: <br>
Set up or troubleshoot the Auto Ontology runtime using the official Helm installation, Docker Compose, developer workflows, or MCP connection to an existing deployment. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to install, troubleshoot, and verify Auto Ontology deployments, connect source databases, and configure MCP access to existing instances. It distinguishes official installation paths from developer workflows and requires confirmation before destructive data removal. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key, OAuth Token, Other [admin account email and password], Other [database credentials], Other [application authentication secret]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Auto Ontology setup troubleshooting](references/troubleshooting.md) <br>
- [Runtime contract](assets/runtime-contract.yaml) <br>
- [Official Helm deployment instructions](../../DEPLOYMENT.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Analysis] <br>
**Output Format:** [Markdown guidance with shell commands, YAML configuration examples, API workflow instructions, and readiness checks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Requests missing deployment details before proposing commands; directs users to enter secrets locally rather than in conversation or command arguments; requires confirmation before destructive removal and redaction before sharing diagnostic output.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
10 evaluation tasks (10 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, equally weighting goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the skill avoided wasted tool calls and token usage, equally weighting tool-call productivity and token efficiency. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison definitions

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The Overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override that gate. The 50% attempt pass threshold is a separate per-task gate.

Positive-case routing is scored under Discoverability. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 usage for each observed agent/case pair and both conditions. Total tokens are prompt plus completion, with cached reads already included in prompt tokens. Efficiency uses uncached prompt plus completion. Token change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage is observed, never estimated. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 85.0% → 95.0% (+10.0 points) |
| Correctness | 64.0% → 98.0% (+34.0 points) |
| Discoverability | 93.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 36.2% → 70.4% (+34.2 points) |
| Efficiency | 88.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.0% → 91.0% (+1.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.3.3 (source: SKILL.md metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
