## Description: <br>
Run the full DEFT smart-data-augmentation loop for NVIDIA TAO Grounding DINO object detection, including zero-shot baseline inference, KPI and per-class gap analysis, weak-image embedding, source-pool mining, ODVG dataset staging, and iterative retraining, with separate source-pool preparation. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to prepare a labeled, embedded source pool and run an audited, disk-backed data-augmentation and retraining workflow for NVIDIA TAO Grounding DINO object detection. It supports full mining-and-retraining loops rather than standalone training, inference, or gap analysis. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [external credential documented by tao-run-on-docker]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Data contract and output layout](references/data-layout.md) <br>
- [Source-pool preparation](references/prep-source-pool.md) <br>
- [Pre-flight checks and summary](references/preflight.md) <br>
- [Pipeline and state contract](references/pipeline-and-state.md) <br>
- [Bundled scripts and stage execution](references/scripts-and-agents.md) <br>
- [Grounding DINO training and inference](references/grounding-dino.md) <br>
- [Detection KPI analysis](references/tao-analyze-detection-kpi.md) <br>
- [Per-class gap analysis](references/tao-analyze-gaps-od-map.md) <br>
- [Image embedding generation](references/tao-generate-image-embeddings.md) <br>
- [Object-detection image mining](references/tao-mine-od-images.md) <br>
- [Mined ODVG dataset staging](references/stage-mined-data.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Model checkpoints, Datasets, Analysis, Reports] <br>
**Output Format:** [Model checkpoint files; COCO JSON and ODVG JSONL annotations; label-map JSON; Parquet embeddings; JSON state and pool reports; JSONL stage logs; Markdown loop report] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Source-pool preparation and the DEFT loop are separate invocations. Accepted stage commits verify artifacts and update state, logs, and the loop report; completion requires a successful require-complete audit. The loop reports mAP without using a metric target as an early-exit gate.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (4 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals present in this run

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison rules

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is diagnostic evidence and does not override this gate. The benchmark also records an Overall score but does not provide a separate aggregation formula for that score.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion and expected workflow adherence.
- Efficiency is the equal-weight mean of tool-call productivity and token efficiency. Positive-case routing belongs to Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- Baseline means the same task attempted without the target skill. Uplift is measured in percentage points from displayed scores. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.
- Token Usage reports actual execution tokens, condition deltas, percentage changes, and observed case coverage. Prompt tokens include cached reads; totals are prompt plus completion without adding cached reads twice. Efficiency instead uses `(prompt - cached) + completion`. Token Change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage is never estimated.

Tier 1 covers static validation, Tier 2 semantic deduplication, and Tier 3 live agent evaluation. Tier 1 analyzer temperature and reasoning effort used provider defaults and were not forwarded; seed was unset and not forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 91.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 30.0% → 100.0% (+70.0 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 11.7% → 87.5% (+75.8 points) |
| Efficiency | 89.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.2% → 78.0% (-14.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
