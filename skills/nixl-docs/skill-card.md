## Description: <br>
Find and read NIXL documentation for APIs, architecture, backends, installation and builds, environment variables, telemetry, troubleshooting, examples, benchmarks, and contribution. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers, engineers, and coding agents working in a NIXL repository clone use this documentation index to locate and read relevant API, architecture, backend, build, configuration, troubleshooting, example, benchmark, and contribution documentation. <br>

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
- [NVIDIA Inference Xfer Library (NIXL)](../../README.md) <br>
- [NIXL Architecture](../../docs/nixl.md) <br>
- [Backend Plugin Interface](../../docs/BackendGuide.md) <br>
- [NIXL Python API](../../docs/python_api.md) <br>
- [Quick Start](../../fern/docs/pages/getting-started/quick-start.md) <br>
- [Backend Selection](../../fern/docs/pages/user-guide/backends/index.md) <br>
- [Building NIXL from Source](../../fern/docs/pages/user-guide/building-nixl/index.md) <br>
- [Environment Variables](../../fern/docs/pages/resources/environment-variables.md) <br>
- [Troubleshooting](../../fern/docs/pages/resources/troubleshooting.md) <br>
- [NIXL Telemetry System](../../docs/telemetry.md) <br>
- [NIXL Examples](../../examples/README.md) <br>
- [NIXL Benchmark](../../benchmark/nixlbench/README.md) <br>
- [Skill Benchmark: nixl-docs](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Documentation references, Analysis] <br>
**Output Format:** [Text with relative documentation paths] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Uses an existing NIXL repository clone; indexed paths are relative to the skill directory.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (5 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

- **Security:** Checks whether the skill is safe to use; scored from `security` (100%).
- **Correctness:** Checks whether the answer is correct; scored from `accuracy` (100%).
- **Discoverability:** Checks whether the right skill was loaded when needed; scored from `skill_execution` (100%). Not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Checks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks whether the run avoided wasted tool calls and token usage; scored from tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The results table includes an overall score. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override this gate.

### Underlying evaluation signals

- `security` (Security): Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and comparison measures

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate.

Baseline means the same task attempted without the target skill. Uplift is the percentage-point difference derived from displayed scores. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual Tier 3 prompt plus completion tokens, including cached prompt reads without counting them twice. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage records observed agent/case execution coverage and is not estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 87.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 84.0% → 92.0% (+8.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 76.7% → 80.0% (+3.3 points) |
| Efficiency | 77.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.0% → 88.7% (-3.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.0.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
