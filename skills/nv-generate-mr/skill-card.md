## Description: <br>
Runs the NV-Generate-CTMR rflow-mr wrapper for engineering-only synthetic body MRI generation or GPU-readiness previews, reporting generated NIfTI paths, geometry, intensity statistics and SHA-256 hashes. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to generate synthetic body MRI volumes, check readiness on a prepared GPU host, or review generation commands and geometry settings for engineering verification. It does not generate paired masks and is not for clinical deployment, clinical interpretation, autonomous diagnosis, regulatory submission or production training data; the documented model weights are NVIDIA Non-Commercial. <br>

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
- [FOV And Downloads](references/fov-and-downloads.md) <br>
- [Runtime manifest and external assets](skill_manifest.yaml) <br>
- [Curated Fixture Catalog](fixtures/README.md) <br>
- [MR synthesis verifier](../../verifiers/mr-synthesis-quality-v1/SKILL.md) <br>
- [Skill Benchmark: nv-generate-mr](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis, Shell commands, Configuration instructions] <br>
**Output Format:** [NIfTI volumes and JSON run or preflight reports; shell invocations for command reviews] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Generated images are 3D image-only MRI volumes without paired segmentation masks. Run reports include geometry, intensity statistics, weight and image SHA-256 hashes, and upstream process logs. Success requires a zero invocation exit code and readable images matching the requested geometry; preflight-only checks skip sampling.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Security:** Checks whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Checks whether the final answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Checks whether the right skill was loaded when needed; scored entirely from `skill_execution`.
- **Effectiveness:** Checks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks whether the workflow avoided wasted tool calls and token usage; combines tool-call productivity (`skill_efficiency`, 50%) and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A; unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an overall score and gates its overall verdict on every configured dimension passing for at least one supported agent. The supplied methodology does not specify the overall score aggregation formula. Overall Tier 3 lift is diagnostic and does not override the verdict gate.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided and the workflow executed.
- `skill_efficiency`: Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether expected workflow behavior was followed.
- `token_efficiency`: Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison measures

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate.

The baseline attempts the same task without the target skill. Uplift is the difference between displayed skill-assisted and baseline scores, in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Discoverability has no applicable no-skill baseline; the comparable Efficiency subset is Token Efficiency only.

Token Usage reports actual Tier 3 tokens for both conditions: prompt tokens include cached reads, so totals are `prompt + completion` without adding cached tokens again. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs and is not estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 92.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 91.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 64.6% → 75.0% (+10.4 points) |
| Efficiency | 95.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 86.8% → 90.4% (+3.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
