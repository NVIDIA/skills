## Description: <br>
Coordinate the end-to-end CAD/source-asset to SimReady workflow, including conversion, material and physics assignment, SimReady conformance, validation, rendering, and optional package creation. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to coordinate conversion of CAD and source assets into simulation-ready USD assets or packages, delegating material, physics, and requested texture assignment to pinned upstream domain skills. It also routes conversion-only and validation-only requests through stage-specific references. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [Other [authenticated Codex or Claude runner]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Workflow and report fields](references/workflow.md) <br>
- [Command patterns](references/commands.md) <br>
- [Content Agents contracts](references/content-agents/README.md) <br>
- [Agentic assignment setup](references/content-agents/agentic.md) <br>
- [Preflight setup and tooling checks](references/preflight/README.md) <br>
- [Asset context research](references/identify-asset-context/README.md) <br>
- [Package source and deliverable checks](references/assemble-package-source/README.md) <br>
- [Troubleshooting](references/troubleshooting.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis, Validation reports] <br>
**Output Format:** [USD assets and optional packages, with consolidated Markdown and JSON reports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Every run, including blocked runs, reports the final USD path or none with a reason, per-stage statuses, overall status, and report JSON path. Overall status is passed, blocked, failed, or needs_rerun. Reports retain assignment mode, upstream revision, native evidence, accepted paths, findings, and next work; reports are kept under pipeline/.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
8 evaluation tasks (7 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |
| Overall | Summary score shown in Results at a Glance; the benchmark does not specify its aggregation formula. The overall verdict requires every configured dimension to pass for at least one supported agent. | Dimension pass gate; lift is diagnostic and does not override it. |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The separate per-task attempt pass threshold is 50%. Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and affected dimensions are marked partial. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 tokens for both conditions. Total tokens are prompt + completion, with cached reads already included in prompt tokens; Efficiency instead uses (prompt - cached) + completion. Delta is with-skill minus without-skill tokens; Change is 100 × (with - without) / without, so negative values mean fewer tokens. Coverage records observed attempts and is never estimated. Uplift is the difference between displayed skill and baseline scores in percentage points. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 81.3% → 100.0% (+18.7 points) |
| Correctness | 70.0% → 100.0% (+30.0 points) |
| Discoverability | 77.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 36.7% → 82.7% (+46.0 points) |
| Efficiency | 85.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.7% → 86.5% (-2.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.3.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
