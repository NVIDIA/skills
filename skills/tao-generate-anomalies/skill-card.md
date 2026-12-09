## Description: <br>
Runs the PAIDF AnomalyGen pipeline to fine-tune on anomaly datasets, generate synthetic anomaly images, evaluate their quality, and search per-sample guidance and crop-ratio parameters. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to fine-tune AnomalyGen on anomaly datasets and generate, evaluate, and refine synthetic anomaly images using either newly trained or existing checkpoints. <br>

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
- [Fine-tuning workflow](references/finetune.md) <br>
- [Fine-tuning commands](references/finetune-commands.md) <br>
- [Inference workflow](references/inference.md) <br>
- [Inference commands](references/inference-commands.md) <br>
- [Setup and checkpoint downloads](references/setup.md) <br>
- [Datasets](references/datasets.md) <br>
- [Test-case preparation](references/prep-testcase.md) <br>
- [SDG inference](references/sdg-inference.md) <br>
- [Evaluation outputs and interpretation](references/eval.md) <br>
- [SDG refinement](references/sdg-refine.md) <br>
- [Guard preflight and custom counts](references/guard-and-custom-counts.md) <br>
- [Docker launch and permissions](references/docker.md) <br>
- [Output layout and verification](references/output-layout.md) <br>
- [Error handling](references/error-handling.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files, Analysis] <br>
**Output Format:** [Shell commands, YAML training configuration, JSONL inference inputs, model checkpoints, synthetic images, CSV evaluation and search summaries, and evaluation logs] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Outputs depend on the selected mode. Evaluated image buckets include SDG_result.csv, per_sample.csv, and eval.log. Search assembles per-sample winners; filtering regenerates low-scoring samples with documented fallbacks to preserve the requested count. Content-guardrail-blocked images are replaced with black images and must not be passed downstream.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the final answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the user's task and expected workflow. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Signals present in this run

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: tool-call productivity; this is the legacy wire identifier, not a routing score.
- `accuracy`: final-answer correctness against the reference answer.
- `goal_accuracy`: whether the user's goal was achieved.
- `behavior_check`: whether the expected workflow behavior was followed.
- `token_efficiency`: actual uncached prompt plus completion usage, accounting for 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override that gate. The 50% attempt pass threshold is a separate per-task gate.

Effectiveness equally weights goal completion and expected workflow adherence. Efficiency equally weights tool-call productivity and token efficiency. Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace the full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 execution usage for observed agent/case pairs in both conditions. Total tokens are prompt plus completion; prompt includes cached reads, so cached tokens are not added twice. The Efficiency score uses `(prompt - cached) + completion`. Token change is `100 * (with - without) / without`; negative means fewer tokens. Coverage is observed, never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 93.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 40.0% → 100.0% (+60.0 points) |
| Discoverability | 75.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 90.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.8% → 80.8% (-12.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.0.1 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
