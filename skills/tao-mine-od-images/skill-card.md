## Description: <br>
Run TAO Data Services TMM unique-neighbor matching mining from embedding parquet files for object detection workflows. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to mine a bijectively assigned set of unique source images closest to target samples for object detection workflows, using existing embedding parquets. It supports global allocation without class constraints and class-stratified allocation when rare classes are specified. <br>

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
- [Skill execution metadata](references/skill_info.yaml) <br>
- [Default unique-neighbor matching specification](assets/default_unique_neighbor_matching.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Configuration instructions, Shell commands] <br>
**Output Format:** [Parquet filepaths and per-iteration intermediates, JSON summary statistics, YAML experiment specification, and optional PNG visualization grids] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The final_unique_files.parquet artifact contains one filepath column. summary.json includes retrieved_unique_count, coverage_pct, and per-class breakdowns when detection files are provided. Preserve the experiment specification beside the outputs to retain selection provenance; visualization requires Pillow and matplotlib.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the workflow avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability instead.
- `accuracy`: measures final-answer correctness against the reference answer.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether the expected workflow behavior was followed.
- `token_efficiency`: measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Positive-case routing belongs to Discoverability; a negative case without a routing target is N/A.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores. Token Usage reports prompt plus completion tokens, including cached reads only once; Efficiency uses `(prompt - cached) + completion`. Token change is `100 * (with - without) / without`; negative means fewer tokens, and coverage is observed rather than estimated.

Tier 1 LLM analysis used `openai/openai/gpt-5.2` through the openai adapter, analyzer revision `2.13.5`, for `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. Provider was not recorded; determinism was `nondeterministic / provider_defaults`. Temperature and reasoning effort were not set and used provider defaults; seed was unset; none were forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 96.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 85.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 12.5% → 100.0% (+87.5 points) |
| Efficiency | 95.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.4% → 91.0% (-1.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
