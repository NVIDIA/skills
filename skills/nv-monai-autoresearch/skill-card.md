## Description: <br>
Supplies the operating contract, record templates, and helper scripts for NV-MONAI-Autoresearch medical-imaging research; the host agent itself plans, runs, and diagnoses the experiments. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and researchers use this skill to initialize or resume medical-imaging research workflows, maintain human-inspectable experiment records, and apply research, authorization, implementation, and evaluation gates. It is for engineering and research only, not clinical decisions or standalone model inference. <br>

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
- [Critic review instruction](references/critic-review.md) <br>
- [Result analysis](references/result-analysis.md) <br>
- [Segmentation analysis](references/segmentation-analysis.md) <br>
- [Registration analysis](references/registration-analysis.md) <br>
- [Generation analysis](references/generation-analysis.md) <br>
- [Representation analysis](references/representation-analysis.md) <br>
- [VLM analysis](references/vlm-analysis.md) <br>
- [Challenge template](assets/challenge_template/challenge.md) <br>
- [Baseline template](assets/challenge_template/baseline_template/baseline.md) <br>
- [Experiment template](assets/challenge_template/baseline_template/runs/exp_template/experiment.md) <br>
- [Visualization contract](assets/challenge_template/shared/visualization/README.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis, JSON reports, Research records, Read-only artifact browser] <br>
**Output Format:** [Markdown research records, JSON initialization and consistency reports, and an optional localhost browser] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Initialization creates only the initial task, dashboard, and trajectory records and runs no experiments. Discovery sealing writes a consistency record; the checker cannot establish scientific validity or truthful reporting. The host agent performs research and experiment execution, and run artifacts belong in the caller's workspace rather than the installed skill.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
8 evaluation tasks (6 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Security:** Is it safe to use? Scored entirely from `security` (100%).
- **Correctness:** Is the answer correct? Scored entirely from `accuracy` (100%).
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution` (100%). Discoverability is not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity (`skill_efficiency`, 50%) and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The report includes an Overall score and a separate overall verdict. The verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override this gate. No additional formula for the displayed Overall score is specified.

### Signals present in this run

- `security` (**Security**): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (**Skill Execution**): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (**Tool Productivity**): measures tool-call productivity; this is the legacy wire identifier, not a routing metric.
- `accuracy` (**Accuracy**): checks final-answer correctness against the reference answer.
- `goal_accuracy` (**Goal Accuracy**): checks whether the user's goal was achieved.
- `behavior_check` (**Behavior Check**): checks whether expected workflow behavior was followed.
- `token_efficiency` (**Token Efficiency**): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage

The usage table reports actual Tier 3 execution tokens for every observed agent/case pair and both conditions. Total tokens are `prompt + completion`; prompt tokens already include cached reads, so cached tokens are not added twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, where negative values mean fewer tokens. Coverage records observed attempts and is never estimated.

### Evaluation provenance

Tier 1 used the `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer` analyzers, all with model `openai/openai/gpt-5.2`, revision `2.13.5`, openai adapter, and provider not recorded. Determinism was recorded as nondeterministic / provider_defaults; temperature and reasoning effort used provider defaults and were not forwarded, and seed was unset and not forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 88.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 93.8% → 100.0% (+6.2 points) |
| Correctness | 77.5% → 97.5% (+20.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 34.9% → 66.7% (+31.8 points) |
| Efficiency | 88.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.8% → 89.9% (+0.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
