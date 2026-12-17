## Description: <br>
Finetunes the NV-Generate-CTMR MAISI VAE on CT/MRI NIfTI datalists. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to validate CT/MRI NIfTI datalists, stage upstream training configurations, and finetune the MAISI VAE on a single NVIDIA CUDA GPU. It is not for clinical deployment, clinical interpretation, autonomous diagnosis, regulatory submission, or production training-data approval; image quality and downstream utility require domain-expert judgment. <br>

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
- [Skill instructions and training configuration](SKILL.md) <br>
- [Skill manifest](skill_manifest.yaml) <br>
- [Preflight fixtures](fixtures/README.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>
- [Downstream MR brain finetuning](../nv-generate-mr-brain-finetune/SKILL.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Configuration instructions, Shell commands, Training logs] <br>
**Output Format:** [JSON run summaries and staged configurations, PyTorch checkpoint files, TensorBoard event files, and shell commands] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Manifest outputs are autoencoder_checkpoint, discriminator_checkpoint, and result_json. Preflight validates datalist paths without GPU training; shipped fixtures contain text placeholders, not training volumes. Training writes staged configurations, checkpoints, logs, and summaries under the caller-selected output directory and may also write model caches. Summaries record loss history, best-checkpoint paths, invocation exit code, and stderr tail; file accounting and command provenance do not establish anatomical realism or downstream utility.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions
- **Overall:** The reported aggregate score is 89.8%. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override this gate.
- **Security:** Checks whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Checks answer correctness; scored entirely from `accuracy`.
- **Discoverability:** Checks whether the right skill was loaded when needed; scored entirely from `skill_execution`. It is not applicable to the no-skill baseline because no installed skill exists to discover.
- **Effectiveness:** Checks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks avoidance of wasted tool calls and token usage; `skill_efficiency` (50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks expected skill selection, avoidance of decoys, and workflow execution.
- `skill_efficiency`: Measures tool-call productivity; this is the legacy wire identifier, not routing quality.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks adherence to expected workflow behavior.
- `token_efficiency`: Measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Thresholds and comparisons
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage measures
With skill and Without skill report actual Tier 3 token usage for observed agent/case pairs. Total tokens equal prompt plus completion, with cached reads already included in prompt and not added twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, so negative means fewer tokens. Coverage records observed attempts and is never estimated; N/A comparisons include their reason. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 50.0% → 100.0% (+50.0 points) |
| Correctness | 80.0% → 100.0% (+20.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 27.1% → 68.8% (+41.7 points) |
| Efficiency | 85.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.1% → 87.4% (+0.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
