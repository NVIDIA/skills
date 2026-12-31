## Description: <br>
Query Auto Ontology through MCP or REST and validate readiness, authentication, conversations, generated SQL, returned rows, and answer claims before presenting results. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to answer business questions through Auto Ontology's governed semantic layer using authenticated MCP or REST access. It guides readiness checks, semantic discovery, conversation handling, and validation of SQL, rows, and prose, withholding claims when material constraints cannot be verified. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key, OAuth Token, Other [browser session cookie]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Grounded query and answer validation](references/query-validation.md) <br>
- [Auto Ontology in a broader stack](references/stack.md) <br>
- [Runtime contract](assets/runtime-contract.yaml) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, API Calls, Query validation findings] <br>
**Output Format:** [Natural-language answers with supporting SQL and returned rows, or explanations of validation gaps and incomplete responses] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [MCP query results are capped at 100 rows and expose row-count and truncation indicators. Validate material intent, SQL, rows, truncation, and prose before presenting claim-bearing answers; withhold unsupported claims. Read-only scope; mutations and publication are handed off to nvidia-ontology-management.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
15 evaluation tasks (15 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Security:** Checks whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Checks whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Checks whether the right skill was loaded when needed; scored entirely from `skill_execution`. It is not applicable to a no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Checks whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` and `behavior_check`.
- **Efficiency:** Checks whether the skill avoided wasted tool calls and token usage; 50% `skill_efficiency` and 50% `token_efficiency`. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an overall score; its aggregation formula is not specified. The overall PASS verdict requires every configured dimension to pass for at least one supported agent; diagnostic lift does not override this gate.

### Underlying signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Measures tool-call productivity using the legacy wire identifier; positive-case routing is scored under Discoverability, not Efficiency.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether the expected workflow behavior was followed.
- `token_efficiency`: Uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Interpretation and usage measures
- Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%.
- Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL. The separate per-task attempt pass threshold is 50%.
- Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points; scores normally use one decimal, with additional precision near thresholds.
- Shared-source comparisons use the same signals and weights for both conditions and do not replace full dimension scores or change the publication verdict. The Efficiency comparison is token-only because the full dimension scores use different evaluator sources.
- Token Usage reports actual usage per observed agent/case pair and condition. Total tokens are prompt plus completion, with cached reads already included in prompt tokens. Efficiency uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill usage; percentage change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage records observed attempts and is not estimated. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 88.1% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 93.3% → 96.7% (+3.4 points) |
| Correctness | 69.3% → 97.3% (+28.0 points) |
| Discoverability | 91.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 41.1% → 66.1% (+25.0 points) |
| Efficiency | 88.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.5% → 90.2% (-2.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.2.3 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
