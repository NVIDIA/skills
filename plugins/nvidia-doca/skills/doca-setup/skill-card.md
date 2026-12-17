## Description: <br>
Helps users verify DOCA installation health, prepare build and runtime environments, diagnose environment-class failures, choose container versus bare-metal deployment paths, and reach a DOCA environment through the NGC container fallback. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers and engineers use this skill to prepare and troubleshoot DOCA environments for BlueField DPUs and ConnectX NICs, identify the appropriate deployment path, and begin container-based learning without NVIDIA hardware. Library API implementation and program-side debugging are routed to other skills. <br>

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
- [Environment capabilities, verification contract, and safety policy](CAPABILITIES.md) <br>
- [DOCA setup workflows](TASKS.md) <br>
- [Deployment recognition and routing](references/recognize.md) <br>
- [No-install workflow](references/no-install.md) <br>
- [Hardware binding-layer commands](references/hardware-binding.md) <br>
- [Command appendix](references/command-appendix.md) <br>
- [DOCA Setup benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Configuration instructions, Workflow routing] <br>
**Output Format:** [Markdown guidance with shell commands and documentation references] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Target-host checks require a confirmed command channel or exact user-returned command output; unavailable target values remain unknown. Host-global changes require explicit user confirmation.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition and scored signals |
|---|---|
| Security | Whether the skill is safe to use; `security` contributes 100%. |
| Correctness | Whether the answer is correct; `accuracy` contributes 100%. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` contributes 100%. |
| Effectiveness | Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Whether the skill avoided wasted tool calls and token usage; `skill_efficiency` (50%) measures tool-call productivity and `token_efficiency` (50%) measures token usage. |
| Overall | The reported overall score and publication gate: PASS requires every configured dimension to pass for at least one supported agent; diagnostic lift does not override that gate. |

### Underlying signals

| Signal | Definition |
|---|---|
| `security` | Checks unsafe operations, secret leakage, and unauthorized access. |
| `accuracy` | Checks final-answer correctness against the reference answer. |
| `skill_execution` | Checks whether the expected skill was selected, decoys were avoided, and the workflow executed. |
| `goal_accuracy` | Checks whether the user's goal was achieved. |
| `behavior_check` | Checks whether expected workflow behavior was followed. |
| `skill_efficiency` | Measures tool-call productivity; this is the legacy wire identifier, not a routing measure. |
| `token_efficiency` | Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency. |

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Token-only comparison uses Token Efficiency alone. Token Usage reports prompt plus completion tokens, including cached reads once; Delta is with-skill minus without-skill usage, Change is `100 * (with - without) / without`, and Coverage records observed attempts without estimation. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 91.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 95.0% → 95.0% (±0.0 points) |
| Discoverability | 93.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 93.3% → 95.8% (+2.5 points) |
| Efficiency | 74.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 82.9% → 82.8% (-0.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
