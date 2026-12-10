## Description: <br>
Measure and investigate Unreal Engine GPU cost, regressions and hitches. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache-2.0 <br>
## Use Case: <br>
Developers and graphics engineers use this skill to measure Unreal Engine GPU pass costs, investigate regressions and hitches, and analyze saved ProfileGPU logs or UTrace captures. The bundled Nsight workflow supports deeper investigations of shader register pressure, occupancy, frame state, GPU faults, and capture or permission problems. <br>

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
- [Nsight workflow for Unreal Engine](references/nsight-for-unreal.md) <br>
- [Nsight CLI reference](references/nsight-cli.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Files, Shell commands] <br>
**Output Format:** [Canonical stdout JSON, Markdown summaries, text logs, CSV timing exports, and binary UTrace capture files] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [ProfileGPU results include exclusive and inclusive timing summaries; parsing existing logs prints to stdout without generating files. UTrace results use schema_version 1 and group statistics by GPU queue and timer, including occurrence counts and inclusive/exclusive total, minimum, mean, median, nearest-rank p95, and maximum in milliseconds. Frame-normalized metrics are included when supported by the exporter. Inclusive parent and child timings and overlapping GPU queues must not be added as elapsed frame time. Capture and analysis artifacts remain in place unless removal is requested.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (4 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Checks whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Checks whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Checks whether the right skill was loaded when needed; scored entirely from `skill_execution`. It is not applicable to the no-skill baseline because no installed skill is available to discover.
- **Effectiveness:** Checks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks whether the workflow avoided wasted tool calls and token usage; combines tool-call productivity (`skill_efficiency`, 50%) with `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an Overall score and gates the Overall verdict on every configured dimension passing for at least one supported agent. The benchmark does not provide a formula for the Overall score.

### Underlying signals

- `security` (**Security**): Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (**Skill Execution**): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (**Tool Productivity**): Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `accuracy` (**Accuracy**): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (**Goal Accuracy**): Checks whether the user's goal was achieved.
- `behavior_check` (**Behavior Check**): Checks whether the expected workflow behavior was followed.
- `token_efficiency` (**Token Efficiency**): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less, with intermediate values NEUTRAL; lift is diagnostic and does not override the dimension-based verdict gate. The 50% per-attempt pass threshold is a separate per-task gate. Shared-source comparisons use the same signals and weights in both conditions and do not replace the full dimension scores or change the publication verdict.

### Token usage

The token table measures actual Tier 3 execution usage for each observed agent/case pair and both conditions. Total tokens are prompt plus completion; prompt includes cached reads, so cached tokens are not added twice. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 94.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 93.3% → 100.0% (+6.7 points) |
| Discoverability | 94.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 78.5% → 95.8% (+17.3 points) |
| Efficiency | 80.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.5% → 90.2% (-0.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.3.0 (source: changelog, released 2025-05-21) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
