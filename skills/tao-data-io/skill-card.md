## Description: <br>
The data-mover for TAO jobs — decides the storage tier (A pre-positioned mount with zero fetch / B volume-from-S3 / C ephemeral in-compute fetch), stages inputs (bulk + annotation-selective + archive extract + HF/NGC PTM), maps credentials to env, routes outputs 3-way with upload-excludes, and runs the compute-frame verify gate. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers running NVIDIA TAO jobs use this support skill to choose storage strategies, stage datasets and pretrained models, and route persistent results across Docker, Kubernetes, SLURM, Brev, and virtualenv workflows. It prescribes compute-frame readability and output-persistence checks without the TAO SDK and does not itself launch containers. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Cloud Credentials, API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Annotation-driven selective download](references/selective_download.py) <br>
- [Selective-download unit tests](references/tests/test_selective_download.py) <br>
- [Skill Benchmark: tao-data-io](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files] <br>
**Output Format:** [Markdown instructions with shell commands, staged data files, and local-path configuration updates] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Annotation-selective staging preserves relative paths and supports Parquet, JSONL, JSON, and CSV; archive extraction uses an idempotence marker; uploads exclude .tao content and configured exclusions. Pre-positioned storage requires no fetch, while nonpersistent output routing produces an explicit warning.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Whether the skill is safe to use; `security` supplies 100% of the score. |
| Correctness | Whether the answer is correct; `accuracy` supplies 100% of the score. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` supplies 100% of the score. Not applicable to a no-skill baseline. |
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Whether tool calls and token usage were productive; `skill_efficiency` (50%) plus `token_efficiency` (50%). Routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. |
| Overall | The benchmark reports an overall score and gates the overall verdict on every configured dimension passing for at least one supported agent; it does not specify an overall-score aggregation formula. |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks expected-skill selection, decoy avoidance, and workflow execution.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks adherence to the expected workflow.
- `skill_efficiency`: tool-call productivity, retained under its legacy wire identifier; routing is not scored here.
- `token_efficiency`: uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Interpretation and usage measures

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 percentage points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the overall verdict gate. The separate per-task attempt pass threshold is 50%.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use identical signals and weights across conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable for the Efficiency baseline comparison.

Token Usage reports observed execution tokens for both conditions: total tokens are prompt plus completion, with cached reads already included in prompt tokens and not added twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so negative values indicate fewer tokens. Coverage records observed attempts and is not estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 98.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 95.9% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.5% → 91.8% (-0.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
