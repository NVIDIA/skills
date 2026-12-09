## Description: <br>
Run `tao-daft validate` to check NVIDIA TAO DAFT datasets for structure, schema, and cross-reference errors. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to validate local NVIDIA TAO DAFT datasets before training, discover the installed validator's supported formats and flags, and interpret validation results. <br>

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
- [DAFT validation workflow and CLI conventions](SKILL.md) <br>
- [Skill Benchmark: tao-validate-dataset-format](BENCHMARK.md) <br>
- [Evaluation task](evals/evals.json) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Analysis, Files] <br>
**Output Format:** [CLI validation results and explanatory text with shell commands] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The CLI reports VALIDATION RESULTS followed by VALIDATION PASSED or VALIDATION FAILED and exits non-zero on failure; capture large outputs to a file and read them in slices.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? Equal-weight mean of goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy`: final-answer correctness against the reference answer.
- `goal_accuracy`: whether the user's goal was achieved.
- `behavior_check`: whether the expected workflow behavior was followed.
- `token_efficiency`: actual uncached prompt plus completion usage; contributes 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate. A negative case without a routing target is N/A; N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Baseline is the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision for threshold-adjacent values; uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline. Only Token Efficiency is comparable for the shared-source Efficiency comparison.

Token Usage reports actual Tier 3 usage for observed agent/case pairs in both conditions. Prompt tokens include cached reads; total tokens are `prompt + completion`, without adding cached tokens twice. Efficiency uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill token usage; Change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage records observed cases and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 97.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 40.0% → 100.0% (+60.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 96.4% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.2% → 92.7% (+0.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
