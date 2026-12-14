## Description: <br>
Checks brain MRI datalists or finetunes the NV-Generate-CTMR MR-Brain v1 diffusion UNet by staging configs, creating embeddings, and training on local NIfTI volumes, with optional pinned-checkpoint downloads and inference, for engineering verification only. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to check brain MRI datalists offline before allocating GPU resources and to prepare or launch diffusion UNet finetuning on user-supplied NIfTI volumes. It supports engineering verification, not clinical interpretation, regulatory submission, or production training-data approval; anatomical realism and downstream utility require domain-expert review. <br>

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
- [Runtime manifest, pinned upstream revisions, and external assets](skill_manifest.yaml) <br>
- [Preflight fixtures](fixtures/README.md) <br>
- [Output schema](validators/output_schema.json) <br>
- [NV-Generate-MR-Brain inference skill](../nv-generate-mr-brain/SKILL.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files, JSON] <br>
**Output Format:** [Shell commands for review; staged JSON configurations and datalists; latent NIfTI embeddings with JSON sidecars; model checkpoints; optional inference images; JSON workflow summary and stdout result.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Preflight reports input file existence, case counts, and modalities without downloading weights or producing a checkpoint. Execution writes staged configs, embeddings, checkpoints, optional inference images, and logs under the caller-provided output directory; model caches may also be written under the upstream checkout and the user's Hugging Face cache. The stdout JSON includes output paths, exit_code, and stderr_tail.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (4 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Security:** asks whether the skill is safe to use; scored entirely by `security`.
- **Correctness:** asks whether the answer is correct; scored entirely by `accuracy`.
- **Discoverability:** asks whether the right skill was loaded when needed; scored entirely by `skill_execution`. It is not applicable to the no-skill baseline because no skill is installed to discover.
- **Effectiveness:** asks whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** asks whether the skill avoided wasted tool calls and token usage; equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. A negative case without a routing target is N/A; N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** the benchmark reports an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent; lift is diagnostic and does not override that gate. No additional aggregate-score formula is specified in the benchmark.

### Underlying evaluation signals

- `security` (**Security**): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (**Skill Execution**): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (**Tool Productivity**): measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `accuracy` (**Accuracy**): checks final-answer correctness against the reference answer.
- `goal_accuracy` (**Goal Accuracy**): checks whether the user's goal was achieved.
- `behavior_check` (**Behavior Check**): checks whether expected workflow behavior was followed.
- `token_efficiency` (**Token Efficiency**): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Comparisons, usage, and thresholds

Baseline means the same task attempted without the target skill. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or alter the publication verdict. Only Token Efficiency is comparable for the Efficiency comparison because the full dimension scores use different evaluator sources. Uplift is the difference between displayed scores in percentage points; scores are rounded to one decimal except where additional precision is needed to preserve the verdict band.

Token Usage reports actual Tier 3 usage for each observed agent/case pair and condition. Total tokens are prompt plus completion; prompt includes cached reads, which are not added twice. Delta is with-skill minus without-skill tokens. Change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage records observed attempts and is never estimated.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those thresholds. The 50% per-attempt pass threshold is a separate per-task gate. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 58.3% → 62.5% (+4.2 points) |
| Efficiency | 95.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 88.5% → 90.4% (+1.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
