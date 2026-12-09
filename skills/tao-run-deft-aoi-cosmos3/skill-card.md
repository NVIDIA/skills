## Description: <br>
Run the disk-backed DEFT AOI improvement loop for NVIDIA Cosmos Reason 3 / Cosmos3 models, using Nano by default and Edge or Super when explicitly requested, with frozen Benchmark evaluation, Proxy-driven mining, AnomalyGen synthetic defects, and iterative Cosmos Framework LoRA SFT through the selected platform's submit/status/logs/cancel contract. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to improve Cosmos3 automated optical inspection with exact bare OK/NG labels, isolated Proxy/Benchmark/Mining datasets, and an approval-gated, resumable training and evaluation loop. It is not intended for rich or reasoning annotations, one-off Cosmos training, or generic anomaly generation. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [environment-supplied or file-based credentials]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Preflight](references/preflight.md) <br>
- [Air-gapped execution](references/air-gap.md) <br>
- [Network bootstrap](references/network-bootstrap.md) <br>
- [Cosmos Reason integration](references/cosmos-reason.md) <br>
- [AOI annotation](references/aoi-annotation.md) <br>
- [Data layout](references/data-layout.md) <br>
- [Pipeline and state](references/pipeline-and-state.md) <br>
- [Metric contract](references/metric-contract.md) <br>
- [Gap analysis](references/gap-analysis.md) <br>
- [AOI image mining](references/tao-mine-aoi-images.md) <br>
- [Anomaly generation](references/tao-generate-anomalies.md) <br>
- [Scripts and agents](references/scripts-and-agents.md) <br>
- [RCCA report template](references/RCCA_REPORT_TEMPLATE.md) <br>
- [RCCA artifact manifest](references/rcca-artifact-manifest.json) <br>
- [Report rendering](references/REPORT_RENDERING.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Configuration instructions, Shell commands, Analysis, Training checkpoints, Reports] <br>
**Output Format:** [JSON state, ShareGPT JSON training arrays, nested TOML specifications, parquet mining targets, native DCP checkpoints with Hydra YAML configuration, Markdown RCCA reports, and an HTML loop report] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Training records contain exactly two images in AOI/golden-reference order and an exact OK or NG assistant label. Stage commits atomically update durable state and refresh the deterministic HTML report; completion requires verified final Benchmark evidence and terminal state.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
3 evaluation tasks (3 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage, combining tool-call productivity and token efficiency equally. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): tool-call productivity; this is a legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Interpretation and thresholds

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate.

Positive-case skill routing is scored under Discoverability, not Efficiency. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights across conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports observed prompt-plus-completion totals, including cached prompt reads without counting them twice. Efficiency instead uses `(prompt - cached) + completion`. Token delta is with-skill minus without-skill usage; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 88.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 33.3% → 100.0% (+66.7 points) |
| Discoverability | 88.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 11.7% → 63.3% (+51.6 points) |
| Efficiency | 92.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.3% → 84.5% (-7.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.2.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
