## Description: <br>
Runs NV-Reason-CT inference on one user-provided 3D NIfTI chest or abdominal CT volume and a text prompt for engineering and research workflows, printing the model's text response and run metadata as JSON. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers, engineers, and researchers use the skill to check local inference readiness and run single-turn NV-Reason-CT inference on authorized CT volumes, retaining JSON responses and runtime provenance for reproducibility and workflow validation. It is not for diagnosis, treatment, triage, patient-facing output, or clinical reporting. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Skill instructions, prerequisites, and limitations](SKILL.md) <br>
- [End-to-end upstream examples](EXAMPLES.md) <br>
- [Skill manifest](skill_manifest.yaml) <br>
- [Output schema](validators/output_schema.json) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, JSON reports, Files] <br>
**Output Format:** [JSON on stdout containing generated response text and run metadata for inference, or a read-only setup diagnostic report; errors and warnings on stderr.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Inference JSON records input geometry and hash, anatomy selection, response text, runtime identity, dependency versions, and limitations. Successful inference writes only stdout. Generation reaching the token ceiling without EOS exits 3 and attempts to save a unique partial_result_*.json under the caller-selected output directory; a saved path is recorded only when saving succeeds. Input, dependency, and inference errors exit 2. Each inference invocation is single-turn and does not preserve conversation history. Generated reasoning is not proof of internal computation or clinical correctness.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
9 evaluation tasks (9 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency. A negative case without a routing target is N/A; N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark reports an overall score and gates its verdict on every configured dimension passing for at least one supported agent; the report does not specify an overall-score aggregation formula.

### Signals
- `security`: Unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Tool-call productivity; the legacy wire identifier does not measure routing, which belongs to Discoverability.
- `accuracy` (Accuracy): Final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Thresholds and comparisons
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the overall verdict gate. The separate per-task attempt pass threshold is 50%.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision near thresholds; uplift is derived from displayed scores and expressed in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.

Token Usage counts prompt plus completion tokens, including cached reads without counting them twice. Efficiency instead uses `(prompt - cached) + completion`. Token delta is with-skill minus without-skill usage; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 90.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 68.9% → 95.6% (+26.7 points) |
| Discoverability | 91.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 48.9% → 75.9% (+27.0 points) |
| Efficiency | 89.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.4% → 90.1% (-1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
