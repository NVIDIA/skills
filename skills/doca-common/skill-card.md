## Description: <br>
Guides hands-on DOCA programming on BlueField DPUs and ConnectX NICs through the shared context lifecycle, device and capability discovery, zero-copy buffer management, progress-engine completions, and two-tier logging model. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
External developers building applications that consume any DOCA library use this skill to configure, build, modify, run, test, and debug the shared runtime foundation, including C/C++ applications and other-language bindings. <br>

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
- [DOCA Common skill definition](SKILL.md) <br>
- [DOCA Common capabilities](CAPABILITIES.md) <br>
- [DOCA Common task workflows](TASKS.md) <br>
- [DOCA Common benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Configuration instructions, Shell commands, Analysis, Code] <br>
**Output Format:** [Markdown guidance with commands and code or build-manifest modifications for the user's project] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Host-inspection commands are run only after the user confirms the agent is on the DOCA host; otherwise commands are supplied for the user to run and unseen values remain unknown. Application changes follow the minimum-diff shipped-sample workflow rather than a bundled sample implementation.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Checks whether the skill is safe to use; `security` supplies 100% of the score. |
| Correctness | Checks whether the answer is correct; `accuracy` supplies 100% of the score. |
| Discoverability | Checks whether the right skill was loaded when needed; `skill_execution` supplies 100% of the score. |
| Effectiveness | Checks whether the skill helped complete the task; equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%). |
| Efficiency | Checks avoidance of wasted tool calls and token usage; tool-call productivity (`skill_efficiency`, 50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted and remaining weights renormalized; such dimensions are marked partial. |
| Overall | The benchmark reports an Overall score and gates its Overall verdict on every configured dimension passing for at least one supported agent; it does not provide an Overall score aggregation formula. |

### Underlying signals

| Signal | Definition |
|---|---|
| `security` | Checks unsafe operations, secret leakage, and unauthorized access. |
| `skill_execution` | Checks whether the expected skill was selected, decoys were avoided, and the workflow executed. |
| `skill_efficiency` | Measures tool-call productivity; this is the legacy wire identifier, not a routing score. |
| `accuracy` | Checks final-answer correctness against the reference answer. |
| `goal_accuracy` | Checks whether the user's goal was achieved. |
| `behavior_check` | Checks whether expected workflow behavior was followed. |
| `token_efficiency` | Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`; supplies 50% of Efficiency. |

### Interpretation and usage measures

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; intermediate values are NEUTRAL. Lift is diagnostic and does not override the dimension-based Overall verdict gate.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision near thresholds; uplift is in percentage points derived from displayed scores.
- Shared-source comparisons use identical signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the Efficiency comparison; Discoverability is not applicable to the no-skill baseline.
- Token Usage reports actual Tier 3 usage for observed agent/case pairs in both conditions. Total tokens are prompt plus completion, including cached reads without adding cached tokens twice. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 100.0% → 95.0% (-5.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 86.3% → 86.3% (±0.0 points) |
| Efficiency | 70.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.1% → 84.5% (+1.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
