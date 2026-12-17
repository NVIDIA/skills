## Description: <br>
Detect the installed DOCA release, validate version coherence across pkg-config doca-common, applications/VERSION, doca_caps --version, and bfver/mlnx-release on BlueField, interpret NGC tags, check capability availability, and diagnose build-versus-runtime drift. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 AND CC-BY-4.0 <br>
## Use Case: <br>
Developers and engineers use this skill to detect and validate DOCA versions, investigate inconsistent installations and build-versus-runtime behavior, and check release-specific capabilities or container version pins. Installation, library-specific API guidance, and general debugging are routed to their corresponding skills. <br>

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
- [Version-handling capabilities and safety policy](CAPABILITIES.md) <br>
- [Version-handling task workflows](TASKS.md) <br>
- [Skill Benchmark: doca-version](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Configuration instructions] <br>
**Output Format:** [Text guidance with shell commands, version-coherence assessments, and diagnostic or configuration steps] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Host inspection commands are executed only after the user confirms the agent is on the target host; otherwise commands are provided for the user to run and unobserved values remain unknown. Version strings and NGC tags must not be invented.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions
- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`; not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, using the legacy `skill_efficiency` wire id (50%), and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark's aggregate score; its aggregation formula is not specified in the supplied report. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override that gate.

### Underlying signals
- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; routing is scored under Discoverability.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): uses actual uncached prompt plus completion usage and supplies 50% of Efficiency.

### Comparisons, usage, and thresholds
Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Scores are rounded to one decimal, with additional precision for threshold-adjacent values. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. The Efficiency comparison is token-only because full dimension scores use different evaluator sources.

Token Usage reports total prompt plus completion tokens, including cached prompt reads once. The Efficiency score instead uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts and is never estimated.

Dimension bands: PASS at 50% or above, NEUTRAL from 40% to below 50%, FAIL below 40%. Overall Tier 3 lift bands: PASS at +5 points or more, FAIL at -10 points or less, otherwise NEUTRAL. The 50% attempt pass threshold is a separate per-task gate. Tier Status reports static validation, semantic deduplication, and live agent evaluation outcomes with validator, finding, agent, and task counts. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 87.5% (-12.5 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 88.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 91.7% → 91.7% (±0.0 points) |
| Efficiency | 81.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.2% → 83.0% (-1.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
