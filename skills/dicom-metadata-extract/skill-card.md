## Description: <br>
Extracts selected header metadata from one DICOM file without reading pixel data and emits JSON reporting which standard PHI tags are populated, without providing anonymization or clinical interpretation. <br>

This skill is for demonstration purposes and not for production usage. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this smallest end-to-end Medical AI Skills example to extract literal DICOM header metadata and flag populated tags in a limited standard PHI-tag subset. It is not for anonymization, private-tag review, pixel PHI detection, clinical deployment, regulatory de-identification, autonomous diagnosis, or patient-facing use. <br>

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
- [Skill definition and usage instructions](SKILL.md) <br>
- [Agent Guide](AGENTS.md) <br>
- [Skill manifest](skill_manifest.yaml) <br>
- [Output JSON schema](validators/output_schema.json) <br>
- [Skill Benchmark: dicom-metadata-extract](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis] <br>
**Output Format:** [JSON printed to stdout or written to a caller-specified file] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Includes transfer_syntax, modality, grouped study/series/image metadata, phi_present, phi_tags_found, and phi_scope_disclaimer; extract only literal header values without inferring clinical meaning. Keep outputs under a caller-provided run directory, check the emitted JSON, and run medagent.verifiers.dicom_metadata_quality_v1 on evidence packs before treating a run as reviewed evidence.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: measures tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy`: checks final-answer correctness against the reference answer.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether expected workflow behavior was followed.
- `token_efficiency`: measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less; intermediate values are NEUTRAL. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override that gate. The 50% per-task attempt pass threshold is a separate gate. The benchmark reports an Overall score but does not specify its aggregation formula.

Positive-case routing is scored under Discoverability. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 tokens for each observed agent/case pair in both conditions. Total tokens are prompt plus completion, including cached reads without counting them twice. Efficiency uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 70.0% → 80.0% (+10.0 points) |
| Discoverability | 87.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 18.3% → 60.0% (+41.7 points) |
| Efficiency | 95.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.2% → 91.5% (-1.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
