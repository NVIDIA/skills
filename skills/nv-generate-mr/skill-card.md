## Description: <br>
Generates synthetic body MRI volumes with NV-Generate-CTMR rflow-mr. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and research engineers use this skill to configure and run upstream rflow-mr generation of image-only synthetic body MRI volumes and inspect engineering validation evidence. It is not for brain MRI, paired segmentation masks, clinical interpretation, autonomous diagnosis, regulatory submission, or production training data without independent legal and quality review. <br>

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
- [Curated Fixture Catalog](fixtures/README.md) <br>
- [Skill Benchmark: nv-generate-mr](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Files, Validation summaries] <br>
**Output Format:** [A single Bash code block for invocation; generated NIfTI MRI volumes and JSON run results.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Outputs are written under a caller-provided run directory. Each run records the staged configuration, model inventory, upstream command, output geometry, spacing, affine, intensity range, and finite-data and non-constant-data checks. No paired segmentation masks are generated; outputs are synthetic and are not clinically meaningful.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (1 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions
- **Security:** asks whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** asks whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** asks whether the right skill was loaded when needed; scored entirely from `skill_execution`. It is not applicable to the no-skill baseline.
- **Effectiveness:** asks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** asks whether execution avoided wasted tool calls and token usage; combines tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** the benchmark reports an overall score and separately gates its verdict on every configured dimension passing for at least one supported agent; diagnostic lift does not override that gate. No overall score aggregation formula is specified.

### Underlying signals
- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks expected skill selection, avoidance of decoys, and workflow execution.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether expected workflow behavior was followed.
- `skill_efficiency`: measures tool-call productivity; this is a legacy wire identifier, and positive-case routing is scored under Discoverability rather than Efficiency. A negative case without a routing target is N/A.
- `token_efficiency`: uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and accounts for 50% of Efficiency.

### Comparisons and thresholds
Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or alter the publication verdict. Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% per-task attempt pass threshold is a separate gate.

### Token usage measures
The token table records total tokens with and without the skill, their delta, percentage change, and observed case coverage. Prompt tokens include cached reads, so total tokens are `prompt + completion` without adding cached tokens twice. Percentage change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage is observed, never estimated. <br>


## Evaluation Results: <br>
> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 83.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 50.0% → 100.0% (+50.0 points) |
| Correctness | 90.0% → 100.0% (+10.0 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 43.8% (+27.1 points) |
| Efficiency | 95.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.2% → 90.5% (+3.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
