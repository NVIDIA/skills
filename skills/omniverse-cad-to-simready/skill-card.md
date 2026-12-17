## Description: <br>
Coordinate conversion, authoring, validation, conformance, rendering and packaging from a source asset to a SimReady asset or package. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this documentation-driven orchestrator for CAD/source-asset to SimReady workflows and individual conversion, material, physics, conformance, validation, rendering or packaging stages. Native Windows supports explicit conversion-only requests; broader workflows require Linux or WSL2. <br>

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
- [Workflow, routing and report contracts](references/workflow.md) <br>
- [Stage command patterns](references/commands.md) <br>
- [Content Agents contracts](references/content-agents/README.md) <br>
- [Agentic runner setup](references/content-agents/agentic.md) <br>
- [Preflight setup and tooling checks](references/preflight/README.md) <br>
- [Asset context research](references/identify-asset-context/README.md) <br>
- [Package source and deliverable checks](references/assemble-package-source/README.md) <br>
- [Troubleshooting](references/troubleshooting.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis, Reports] <br>
**Output Format:** [USD assets and consolidated Markdown and JSON reports; PNG renders and packaged deliverables when in scope] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Every run, including blocked runs, ends with the final USD path or none with a reason, a per-stage status table, an overall status of passed, blocked, failed or needs_rerun, and the report JSON path. Preserve stage evidence and accepted output paths. Local conversion/validation requires no OAuth token or API key; agentic Material/Physics/Texture requires an authenticated runner. Rendering and packaging remain subject to readiness and validation gates.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
8 evaluation tasks (7 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Overall:** The benchmark's aggregate result; the overall verdict is PASS only when every configured dimension passes for at least one supported agent. Lift is diagnostic and does not override this gate.
- **Security:** Whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution`. Not applicable to the no-skill baseline because no installed skill exists to discover.
- **Effectiveness:** Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether the run avoided wasted tool calls and token usage; equal-weight mean of tool-call productivity (`skill_efficiency`, 50%) and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized and the dimension is marked partial.

### Signals
- `security` (**Security**): Checks unsafe operations, secret leakage and unauthorized access.
- `accuracy` (**Accuracy**): Checks final-answer correctness against the reference answer.
- `skill_execution` (**Skill Execution**): Checks expected skill selection, avoidance of decoys and workflow execution.
- `goal_accuracy` (**Goal Accuracy**): Checks whether the user's goal was achieved.
- `behavior_check` (**Behavior Check**): Checks adherence to expected workflow behavior.
- `skill_efficiency` (**Tool Productivity**): Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `token_efficiency` (**Token Efficiency**): Uses actual uncached prompt plus completion token usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Comparisons, usage and thresholds
Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, except threshold-adjacent values retain additional precision; uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the verdict. The token-only Efficiency comparison uses only Token Efficiency because the full dimension scores use different evaluator sources.

Token Usage reports actual Tier 3 usage for each observed agent/case pair and both conditions. Total tokens are `prompt + completion`; prompt tokens already include cached reads. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL. The 50% attempt pass threshold is a separate per-task gate. Tier Status records static validation, semantic deduplication and live agent evaluation outcomes, including validator, finding, agent and task counts. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 90.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 81.3% → 100.0% (+18.7 points) |
| Correctness | 72.5% → 100.0% (+27.5 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 42.9% → 82.7% (+39.8 points) |
| Efficiency | 90.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.3% → 87.1% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.3.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
