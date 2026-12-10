## Description: <br>
Runs single-node TAO container actions on a local or SSH-accessible remote Docker daemon through submit, status, logs, and cancel operations, integrating job records, data staging, and secret-redaction linting without the TAO SDK. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to run and manage single-node NVIDIA TAO jobs on local or remote GPU hosts using Docker rather than the TAO SDK. It provides execution lifecycle operations and guidance for GPU selection, authentication, mounts, output ownership, inspection, and troubleshooting. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key, Cloud Credentials, Other [SSH key]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Docker execution instructions and operational reference](SKILL.md) <br>
- [Skill runtime information](references/skill_info.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files, Job status, Logs] <br>
**Output Format:** [Markdown with Bash code blocks, YAML specification files, job-record updates, and Docker CLI status and log output] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Submission stages inputs, requires secret-redaction linting, and opens the job record before launching a detached container. Job states use PENDING, RUNNING, COMPLETE, ERROR, CANCELED, or UNKNOWN; tier C results must be uploaded before container removal.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Whether the skill is safe to use; scored entirely from `security`. |
| Correctness | Whether the answer is correct; scored entirely from `accuracy`. |
| Discoverability | Whether the right skill was loaded when needed; scored entirely from `skill_execution`. It is not applicable to the no-skill baseline because no installed skill is available to discover. |
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Whether the skill avoided wasted tool calls and token usage; `skill_efficiency` (50%, tool-call productivity) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. N/A sources are omitted and remaining weights are renormalized; such a dimension is marked partial. |
| Overall | The overall score is reported in Results at a Glance. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override this gate. |

### Underlying signals present in this run

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and supplies 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision for threshold-adjacent values; uplift uses the displayed scores and is expressed in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage measures

Token totals are prompt plus completion tokens; prompt tokens already include cached reads, so cached tokens are not added twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage. Change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage records observed skill and baseline runs and is never estimated. N/A comparisons include their reason in the coverage column.

Tier 1 used five SkillSpector analyzers with `openai/openai/gpt-5.2`, revision `2.13.5`, through the openai adapter. Provider was not recorded, and determinism was recorded as nondeterministic / provider_defaults; temperature and reasoning effort used provider defaults and seed was unset. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 92.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 14.6% → 75.0% (+60.4 points) |
| Efficiency | 94.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.6% → 88.7% (-3.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
