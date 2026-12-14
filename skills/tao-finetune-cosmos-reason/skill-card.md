## Description: <br>
Shared Cosmos3 frontend that explicitly routes Cosmos Framework and Cosmos-RL, validates runtime model/video-dataset/SLURM inputs, consumes an SQSH or packaged backend image, optionally plans explicit clean source builds, prepares checkpoints, validates the first update in-process, and returns token-weighted losses and task-aware accuracy. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to plan, validate, launch, and monitor Cosmos3 training and evaluation through Cosmos Framework or Cosmos-RL on supported container platforms. It supports dense and PEFT training, checkpoint preparation, and reproducible backend comparisons with explicit runtime and dataset contracts. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key, Other [SSH key]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Detailed guide](references/detailed-guide.md) <br>
- [Skill information and backend contracts](references/skill_info.yaml) <br>
- [Backend operations](references/cosmos-backend-operations.md) <br>
- [Dataset specifications](references/cosmos-data-specs.md) <br>
- [Training parameters](references/cosmos-reason-parameters.md) <br>
- [Action parameters](references/cosmos-actions-parameters.md) <br>
- [Launch reference](references/cosmos-reason-launch.md) <br>
- [Evaluation reference](references/cosmos-reason-evaluate.md) <br>
- [Reproducibility gates](references/cosmos-reproducibility-gates.md) <br>
- [Cosmos Framework backend](references/cosmos-framework-backend.yaml) <br>
- [Cosmos-RL backend](references/cosmos-rl-backend.yaml) <br>
- [AutoML reference](references/cosmos-reason-automl.md) <br>
- [Single-GPU video reference](references/cosmos-reason-single-gpu-video.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Files, Analysis] <br>
**Output Format:** [Backend-native TOML, environment configuration, Bash/SLURM job scripts, JSON plans and metadata, and metric reports] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Sealed plan artifacts and fingerprinted inputs support reproducibility. Completion requires independent child exit zero, structured SUCCESS, finite global train/validation loss, checkpoint completion, and a final evaluator metric. Training and validation losses are globally reduced and token-weighted; accuracy is example-weighted over records with a task-defined accuracy metric. Metadata excludes credentials.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
7 evaluation tasks (7 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the final answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Positive-case routing belongs to Discoverability; a negative case without a routing target is N/A.

The baseline attempts the same task without the target skill. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline. Only Token Efficiency is comparable for the Efficiency comparison because the full dimension scores use different evaluator sources.

Token usage totals are prompt + completion; prompt already includes cached reads, so cached tokens are not added twice. The Efficiency score instead uses (prompt - cached) + completion. Token change is 100 * (with - without) / without; negative values mean fewer tokens. Coverage records observed agent/case pairs and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 86.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 45.7% → 94.3% (+48.6 points) |
| Discoverability | 87.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 15.3% → 57.3% (+42.0 points) |
| Efficiency | 91.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.4% → 83.5% (-8.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.3.6 (source: SKILL.md metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
