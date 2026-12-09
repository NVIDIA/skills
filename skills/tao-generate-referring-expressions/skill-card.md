## Description: <br>
Four-step image referring-expression pipeline: turns images plus KITTI bounding-box labels into region descriptions, scene captions, grounded referring expressions, and (optionally) verified expressions via VLM distillation. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to generate referring-expression annotations from images and KITTI bounding-box labels, including per-object descriptions, scene captions, grouped grounding phrases, and optional bounding-box verification. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Image Referring Expression — Full Configuration Reference](references/configuration.md) <br>
- [vLLM Server Setup](references/vllm_server.md) <br>
- [Skill Benchmark: tao-generate-referring-expressions](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Referring-expression annotations, Scene captions, Bounding-box annotations] <br>
**Output Format:** [JSONL, legacy per-image .txt.stepN files, or both] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Writes seed records and per-step annotations beneath results_dir; annotations.jsonl contains the last completed step's output. Completed images are skipped on rerun unless force reprocessing is enabled. The optional verification step removes mismatched bounding boxes or adjusts their coordinates.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Whether the skill is safe to use; `security` supplies 100% of the dimension. |
| Correctness | Whether the answer is correct; `accuracy` supplies 100% of the dimension. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` supplies 100% of the dimension. Discoverability is not applicable to a no-skill baseline because no skill is installed to discover. |
| Effectiveness | Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Whether execution avoided wasted tool calls and token usage; `skill_efficiency` (tool-call productivity, 50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. |
| Overall | The benchmark's overall verdict passes only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic and does not override this gate. |

### Signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Measures tool-call productivity; this legacy wire identifier does not measure routing.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether expected workflow behavior was followed.
- `token_efficiency`: Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision near thresholds; uplift uses displayed scores and is expressed in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage

Total tokens are prompt plus completion tokens; prompt tokens already include cached reads, so cached tokens are not added twice. Token change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage records observed agent/case pairs and is never estimated. The token-only comparison is distinct from the full Efficiency dimension.

### Static-analysis provenance

Tier 1 SkillSpector used adapter `openai`, model `openai/openai/gpt-5.2`, and analyzer revision `2.13.5` for `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. The provider was not recorded; determinism was `nondeterministic / provider_defaults`. Temperature and reasoning effort used provider defaults, seed was unset, and none of these controls was forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 97.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 93.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.1% → 87.6% (-5.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
