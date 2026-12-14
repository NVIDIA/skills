## Description: <br>
Token-efficient execution kit for repeated TAO agentic workflows that compiles a skill into stage cards once with a strong model, then executes them in fresh, small headless sessions coordinated by a bash driver. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to compile repeated TAO workflows into reusable stage-card packs and execute them with bounded context, on-disk state, and harness-specific guards and command recording. It targets repeated workflows, token-cost reduction, and execution on models with smaller context windows. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [State and environment contracts](references/CONTRACTS.md) <br>
- [Measurement protocol, thresholds, and provenance](references/MEASUREMENT.md) <br>
- [Card authoring walkthrough](references/CARD_AUTHORING.md) <br>
- [Initial card compilation prompt](references/authoring_prompt.md) <br>
- [Small-model card authoring rules](references/authoring_prompt_v2.md) <br>
- [Pi adapter](adapters/pi/README.md) <br>
- [Claude Code adapter](adapters/claude-code/README.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Code, Shell commands, Execution logs] <br>
**Output Format:** [Markdown stage cards, Bash drivers, on-disk workflow state, and command and driver logs] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Authoring writes cards without running the workflow. Execution uses one fresh headless session per stage, halts on committed errors without automatic retry, and exits successfully only after verified completion; round-cap exhaustion exits nonzero.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Whether the skill is safe to use; scored entirely from `security` (100%).
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy` (100%).
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution` (100%).
- **Effectiveness:** Whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether execution avoided wasted tool calls and token usage; `skill_efficiency` (50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark's aggregate score. Its verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override this gate. The report does not specify the aggregate-score formula.

### Underlying signals

- `security` (Security): Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Thresholds and usage accounting

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% per-task attempt pass threshold is a separate gate.

Token Usage reports actual Tier 3 usage for each observed agent/case pair and both conditions. Total tokens are `prompt + completion`; prompt tokens already include cached reads. Delta compares with-skill to without-skill totals; Change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage records observed cases and is never estimated.

### Static-analysis model provenance

Tier 1 used `openai/openai/gpt-5.2` through the openai adapter, analyzer revision `2.13.5`, for `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. Provider was not recorded; determinism was `nondeterministic / provider_defaults`. Temperature and reasoning effort used provider defaults; seed was unset, and none of these controls was forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 89.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 10.0% → 75.0% (+65.0 points) |
| Efficiency | 94.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.6% → 88.6% (-4.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
