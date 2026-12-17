## Description: <br>
Guides hands-on DOCA AES-GCM work on BlueField DPUs and ConnectX NICs, including encrypt/decrypt task configuration, capability queries, buffer sizing and permissions, published-vector validation, and security-critical authentication-tag failure handling. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers building applications that consume the DOCA AES-GCM library use this skill to configure, build, modify, run, test, and debug hardware-accelerated authenticated encryption and decryption. It supports C/C++ consumers and developers wrapping the public C ABI through other-language bindings; DOCA installation and key management are outside its scope. <br>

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
- [DOCA AES-GCM capabilities, safety, and version guidance](CAPABILITIES.md) <br>
- [DOCA AES-GCM task workflows](TASKS.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Code, Analysis] <br>
**Output Format:** [Markdown guidance with commands and code for the user's DOCA application] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Routes developers to installed DOCA samples for minimum-diff modifications rather than shipping application source or test vectors; requires a live DOCA installation for validation and user confirmation before directly inspecting the DOCA host.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition and scored signals |
|---|---|
| Overall | The report's overall score; publication PASS requires every configured dimension to pass for at least one supported agent. The benchmark does not specify an overall-score aggregation formula. |
| Security | Whether the skill is safe to use; `security` (100%). |
| Correctness | Whether the answer is correct; `accuracy` (100%). |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` (100%). |
| Effectiveness | Whether the skill helped complete the task; `goal_accuracy` (50%) plus `behavior_check` (50%). |
| Efficiency | Whether wasted tool calls and token usage were avoided; `skill_efficiency` (50%) plus `token_efficiency` (50%). |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks expected-skill selection, decoy avoidance, and workflow execution.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks adherence to the expected workflow behavior.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Interpretation and usage signals

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; otherwise NEUTRAL. Lift is diagnostic and does not override the publication gate.
- The 50% attempt pass threshold is a separate per-task gate.
- N/A sources are omitted and remaining weights renormalized; dimensions using only available configured signals are partial. A negative case without a routing target is N/A for routing.
- Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Scores are rounded to one decimal, with additional precision near thresholds.
- Shared-source comparisons use identical signals and weights in both conditions; they do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to a no-skill baseline, and only Token Efficiency is comparable for the Efficiency comparison.
- Token Usage reports actual Tier 3 execution tokens by agent/case and condition. Prompt tokens include cached reads; total tokens are `prompt + completion`, without adding cached tokens twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, where negative means fewer tokens. Coverage records observed task attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 100.0% → 90.0% (-10.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 77.1% → 65.6% (-11.5 points) |
| Efficiency | 71.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 85.2% → 85.2% (±0.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
