## Description: <br>
Entry point for writing or debugging code that calls cuOpt for routing, LP, MILP and QP through Python, C, Java, the CLI, or REST and gRPC servers, with guidance on settings, API details and gotchas. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill when writing or debugging cuOpt integrations, locating version-appropriate API and settings documentation, and resolving common modeling errors or unexpected solver behavior. <br>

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
- [cuOpt skill instructions and documentation index](SKILL.md) <br>
- [cuOpt documentation source](../../docs/cuopt/source/) <br>
- [cuOpt FAQ source](../../docs/cuopt/source/faq.rst) <br>
- [cuOpt skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Analysis, Configuration instructions] <br>
**Output Format:** [Text or Markdown guidance with code examples and documentation references] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Guidance prioritizes the installed package for version-matched details and release-tagged documentation for other interfaces and settings; latest documentation and main may not match a released version.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (6 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Security:** Checks whether the skill is safe to use; scored from `security` (100%).
- **Correctness:** Checks whether the answer is correct; scored from `accuracy` (100%).
- **Discoverability:** Checks whether the right skill was loaded when needed; scored from `skill_execution` (100%).
- **Effectiveness:** Checks whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks whether tool calls and token usage were productive; equal-weight mean of `skill_efficiency` (50%) and `token_efficiency` (50%).
- **Overall:** The benchmark reports an Overall score and separately gates the Overall verdict on every configured dimension passing for at least one supported agent; lift is diagnostic and does not override this gate.

### Signals
- `security` (Security): Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire id, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Thresholds and comparisons
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Positive-case skill routing belongs to Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Baseline attempts omit the target skill. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

### Token usage
Execution token totals are prompt plus completion, with cached reads included in prompt and not added twice. Efficiency instead uses `(prompt - cached) + completion`. Delta compares with-skill to without-skill totals; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 76.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 91.7% (-8.3 points) |
| Correctness | 66.7% → 86.7% (+20.0 points) |
| Discoverability | 90.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 37.5% → 52.1% (+14.6 points) |
| Efficiency | 60.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 81.9% → 84.5% (+2.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
26.12.00 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
