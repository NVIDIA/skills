## Description: <br>
Guides hands-on DOCA GPUNetIO programming, including GPU-visible Ethernet queues, per-device GPU contexts, persistent CUDA kernels, capability checks, GPU buffer registration, and GPUNetIO error diagnosis. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers building applications that consume DOCA GPUNetIO use this skill to configure, build, modify, run, test, and debug host-side C/C++ setup and CUDA kernels for GPU-initiated networking. It assumes DOCA, a compatible CUDA toolkit, suitable hardware, and underlying DOCA Ethernet queues are already configured. <br>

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
- [GPUNetIO capabilities and safety policy](CAPABILITIES.md) <br>
- [GPUNetIO task workflows](TASKS.md) <br>
- [Skill Benchmark: doca-gpunetio](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Code modification guidance, Analysis] <br>
**Output Format:** [Markdown guidance with commands and C/C++ or CUDA programming instructions] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Routes users to installed samples and prescribes minimum-diff modifications rather than shipping application or kernel source; build manifests are constructed in the user's project against the installed DOCA and CUDA versions. Host inspection commands are executed only when the execution environment is on the user's DOCA host; otherwise commands are provided for the user and unseen values remain unknown.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task, combining goal completion and expected workflow adherence equally. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether the expected workflow behavior was followed.
- `skill_efficiency`: tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency`: actual uncached prompt plus completion usage, accounting for 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate.

Positive-case skill routing is scored under Discoverability. A negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Baseline means the same task attempted without the target skill. Uplift is measured in percentage points from displayed baseline and skill-assisted scores. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage reports actual observed Tier 3 usage for both conditions. Total tokens are prompt + completion, including cached reads without adding them twice. Efficiency uses (prompt - cached) + completion. Delta is with-skill minus without-skill tokens; Change is 100 × (with - without) / without, with negative values indicating fewer tokens. Coverage records observed attempts rather than estimates. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 87.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 95.8% → 75.0% (-20.8 points) |
| Efficiency | 67.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 81.1% → 81.9% (+0.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
