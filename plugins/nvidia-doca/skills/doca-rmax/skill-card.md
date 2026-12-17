## Description: <br>
Provides guidance for configuring, building, modifying, running, testing, and debugging timing-precise DOCA Rivermax receive streams on a target BlueField DPU with the Rivermax libraries and a valid license installed. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers building applications that call the DOCA Rivermax C ABI, directly in C/C++ or through other-language bindings, use this skill to develop and troubleshoot timing-precise receive streams for SMPTE ST 2110 media, market data, and scientific feeds on BlueField DPUs. It guides prerequisite checks, stream lifecycle, capability discovery, and layer-specific diagnosis while routing SDK installation, license management, queue programming, and steering to the appropriate documentation or skills. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [Other [Rivermax license file]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [DOCA Rivermax capabilities, version overlay, errors, observability, safety](CAPABILITIES.md) <br>
- [DOCA Rivermax task workflows](TASKS.md) <br>
- [Skill Benchmark: doca-rmax](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Configuration instructions, Code] <br>
**Output Format:** [Markdown guidance with commands and project-specific code or build-manifest modifications] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Guidance rather than a bundled application or template collection; modifications start from installed DOCA samples, and exact API symbols and supported capabilities must be verified against the user's installed versions and device. Host inspection commands are executed only after the user confirms the agent is on the target host; otherwise commands are provided for the user to run.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution`. Not applicable to the no-skill baseline because no installed skill exists to discover.
- **Effectiveness:** Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether tool calls and token usage were productive; equal-weight mean of `skill_efficiency` (50%) and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark's aggregate score, reported as 90.2%; no comparable baseline score or uplift is available. Its publication gate requires every configured dimension to pass for at least one supported agent; diagnostic lift does not override that gate.

### Underlying signals

- `security` (Security): Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): Checks expected skill selection, avoidance of decoys, and workflow execution.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `token_efficiency` (Token Efficiency): Measures actual uncached prompt plus completion usage, accounting for 50% of Efficiency.

### Thresholds and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with extra precision near thresholds; uplift is derived from displayed scores in percentage points. Shared-source comparisons use identical signals and weights across conditions and do not replace full dimension scores or alter the publication verdict. Only Token Efficiency is comparable for the Efficiency comparison because the full dimension scores use different evaluator sources.

### Token usage measures

With skill and Without skill report actual Tier 3 prompt-plus-completion tokens for each observed agent/case pair. Prompt tokens include cached reads, so cached tokens are not added twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts for each condition and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 90.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) |
| Correctness | 95.0% → 100.0% (+5.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 75.0% → 95.8% (+20.8 points) |
| Efficiency | 60.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 78.1% → 79.3% (+1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
