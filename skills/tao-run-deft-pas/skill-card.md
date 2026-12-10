## Description: <br>
Run iterative improvement for NVIDIA TAO CLIP / SigLIP image-text retrieval on attribute-labelled data. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this workflow to improve image-text retrieval through dataset preparation, zero-shot evaluation, attribute gap analysis, caption-space k-NN mining, history-aware selection, retraining, and re-evaluation. It supports bounded, resumable runs on Docker, SLURM, Kubernetes, Brev, or virtualenv, with approval before execution and audited completion. <br>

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
- [Preflight and approval](references/preflight.md) <br>
- [Stage commands and script interfaces](references/scripts-and-agents.md) <br>
- [Platform execution](references/platform-execution.md) <br>
- [Pipeline state and recovery](references/pipeline-and-state.md) <br>
- [Dataset and archive layout](references/data-layout.md) <br>
- [Metric contract](references/metric-contract.md) <br>
- [Attribute gap analysis](references/gap-analysis.md) <br>
- [Embedding, mining, and history selection](references/mining.md) <br>
- [Visualization](references/visualization.md) <br>
- [CLIP training, evaluation, and checkpoints](references/clip-train-eval.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Model checkpoints, Evaluation metrics, Reports] <br>
**Output Format:** [HTML report; JSON and JSONL run state, summaries, and logs; CSV metrics; Parquet data artifacts; trained checkpoints including model_state.pth; final completion summary] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Schema-validated, iteration-scoped artifacts are committed through journaled state updates and checked by audits. Successful completion requires a KPI-met or max-iterations stop, an HTML report, and a passing require-complete audit; hard_stop is a failed terminal outcome.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
20 evaluation tasks (20 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Checks whether the skill is safe to use. | `security` (100%) |
| Correctness | Checks whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Checks whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Checks whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Checks whether the skill avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate.

Positive-case routing is scored under Discoverability, not Efficiency. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable for the reported Efficiency comparison.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed skill-assisted and baseline scores, in percentage points. Token Usage reports prompt plus completion tokens, including cached prompt reads only once; the Efficiency score instead uses `(prompt - cached) + completion`. Token delta is with-skill minus without-skill usage; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs and is not estimated. Tier Status records static validation, semantic deduplication, and live agent evaluation outcomes, including validator, finding, agent, and task counts. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 83.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 37.0% → 96.0% (+59.0 points) |
| Discoverability | 69.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 19.5% → 60.7% (+41.2 points) |
| Efficiency | 92.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.6% → 84.4% (-8.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.4.1 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
