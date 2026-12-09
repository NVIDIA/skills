## Description: <br>
Run the canonical NVIDIA AOI three-phase training pipeline — Phase 1 AutoML baseline (HPO), Phase 2 DEFT loop (RCA → SDG → mining → plain-train retrain), Phase 3 AutoML refinement on the DEFT-augmented dataset. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to orchestrate end-to-end NVIDIA TAO training for AOI ChangeNet models, chaining AutoML tuning, DEFT data improvement, and final AutoML refinement through a single consolidated preflight approval. The same handoff pattern supports non-AOI DEFT applications through the corresponding downstream skills. <br>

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
- [Consolidated Preflight](references/consolidated-preflight.md) <br>
- [Phase Handoffs](references/phase-handoffs.md) <br>
- [Pitfalls and Quality Checks](references/pitfalls-and-quality-checks.md) <br>
- [Quick Start Example](references/quick-start-example.md) <br>
- [Skill Benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Configuration instructions, Analysis] <br>
**Output Format:** [Model checkpoints, YAML training specifications, augmented training CSV files, JSON pipeline state, an HTML DEFT loop report, and a final trajectory summary] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Delegates execution to AutoML and DEFT skills; reuses Phase 1's winning checkpoint as DEFT's baseline and warm-starts Phase 3 from the DEFT iteration winner. Phase 3's winning checkpoint is the deliverable, with no separate final retrain; the reporting handoff can fall back to the loop's best checkpoint if Phase 3 regresses. Phase 3 is skipped if DEFT hard-stops without a validated augmented CSV.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Checks whether the skill is safe to use. | `security` (100%) |
| Correctness | Checks whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Checks whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Checks whether the skill helped complete the task, equally weighting goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Checks whether the run avoided wasted tool calls and token usage, equally weighting tool-call productivity and token efficiency. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Signals present in this run

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire id, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less; intermediate lift is NEUTRAL. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override that gate. The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.

Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Shared-source comparisons use the same signals and weights in both conditions, without replacing the full dimension scores or changing the publication verdict.

Token Usage reports observed prompt plus completion tokens, including cached reads only once. Efficiency instead uses `(prompt - cached) + completion`. Token Change is `100 * (with - without) / without`; a negative value means fewer tokens. Coverage records observed agent/case pairs rather than estimates.

### Static-analysis provenance

Tier 1 used SkillSpector analyzer revision `2.13.5`, OpenAI adapter, and model `openai/openai/gpt-5.2` for `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. The provider was not recorded. All five analyses were recorded as nondeterministic / provider_defaults; temperature, seed, and reasoning effort were not set or forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 95.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 40.0% → 100.0% (+60.0 points) |
| Discoverability | 85.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 93.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.8% → 87.1% (-5.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
