## Description: <br>
Run the full DEFT AOI improvement loop for NVIDIA TAO VisualChangeNet / ChangeNet PCB inspection models: baseline evaluate, RCA, Cosmos AnomalyGen / AMP synthetic defects, k-NN mining, retraining, and deployment gating against a customer-defined primary metric and optional constraints. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to run iterative improvement of AOI / PCB-defect inspection models, preserving customer-defined metrics and constraints through evaluation, root-cause analysis, synthetic defect generation, mining, retraining, and deployment gating. It supports network-enabled or air-gapped execution with pre-staged assets and requires pre-flight approval before side-effecting work. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Air-gap activation and offline execution](references/air-gap.md) <br>
- [Network-enabled bootstrap](references/network-bootstrap.md) <br>
- [Data contract and output layout](references/data-layout.md) <br>
- [Customer metric contract and evaluator adapter](references/metric-contract.md) <br>
- [Pre-flight checks and approval summary](references/preflight.md) <br>
- [Pipeline and durable state](references/pipeline-and-state.md) <br>
- [Bundled scripts and stage mappings](references/scripts-and-agents.md) <br>
- [Visual ChangeNet training and evaluation](references/visual-changenet.md) <br>
- [Root-cause analysis](references/tao-analyze-gaps-visual-changenet.md) <br>
- [Synthetic anomaly generation](references/tao-generate-anomalies.md) <br>
- [AOI image mining](references/tao-mine-aoi-images.md) <br>
- [Visual ChangeNet sample routing](references/tao-route-visual-changenet-samples.md) <br>
- [Report rendering](references/REPORT_RENDERING.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis, Trained model checkpoints, Evaluation results] <br>
**Output Format:** [Model checkpoints, inference CSV files, JSON state and metric results, and a deterministic HTML loop report] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Stage commits atomically update durable state and ordered events and refresh the HTML report; completion requires successful finalization and fresh state evidence, not a report or checkpoint alone.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
3 evaluation tasks (3 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the final answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether expected workflow behavior was followed.
- `skill_efficiency`: measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency`: measures actual uncached prompt plus completion usage, accounting for 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate. Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Baseline is the same task attempted without the target skill. Uplift is measured in percentage points from displayed scores. Discoverability is not applicable to the no-skill baseline. The shared-source Efficiency comparison uses only Token Efficiency, not the full dimension scores.

Token Usage reports actual Tier 3 execution usage for each observed agent/case pair and both conditions. Total tokens are prompt + completion, with cached reads already included in prompt tokens and not added twice. Efficiency uses (prompt - cached) + completion. Token change is 100 * (with - without) / without; negative means fewer tokens. Coverage records observed attempts and is never estimated.

Tier 1 static validation and Tier 2 semantic deduplication report validator and finding counts; Tier 3 reports live evaluation agent and task counts. Tier 1 SkillSpector analyzer provenance records nondeterministic / provider_defaults execution; temperature and reasoning effort used provider defaults, and no seed was set. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 87.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 81.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 22.2% → 63.9% (+41.7 points) |
| Efficiency | 91.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.7% → 83.5% (-9.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
