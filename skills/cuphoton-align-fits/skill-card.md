## Description: <br>
Reproject FITS exposures onto a chosen reference image with cuPhoton xRep. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and astronomy researchers use this skill to align FITS exposures to a reference celestial WCS grid with cuPhoton xRep, propagate variance and quality flags, and check overlap and source alignment before comparing images. <br>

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
- [Evaluation notes for cuphoton-align-fits](evals/EVAL.md) <br>
- [Skill Benchmark: cuphoton-align-fits](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Code, Files, Analysis] <br>
**Output Format:** [Shell commands and Python code; FITS image cubes or aligned science, variance, and mask arrays; alignment-check summaries] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The cuPhoton 0.2.2 CLI writes a float32 FITS cube without science BUNIT. Report input units and verify or convert every exposure before assigning a common output unit. Saved science, variance, and mask arrays should carry the destination WCS and preserve their respective units and mask-bit meanings.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
12 evaluation tasks (10 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

- **Overall:** The Results at a Glance table reports an overall score. The publication gate is PASS only when every configured dimension passes for at least one supported agent; the benchmark does not specify an overall-score aggregation formula. Tier 3 lift is diagnostic and does not override this gate.
- **Security:** Whether the skill is safe to use; scored entirely from `security`.
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy`.
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution`. It is not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether the skill avoided wasted tool calls and token usage; `skill_efficiency` tool-call productivity (50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. A negative case without a routing target is N/A. Unavailable sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Underlying signals

- **`security` (Security):** Checks unsafe operations, secret leakage, and unauthorized access.
- **`accuracy` (Accuracy):** Checks final-answer correctness against the reference answer.
- **`skill_execution` (Skill Execution):** Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- **`goal_accuracy` (Goal Accuracy):** Checks whether the user's goal was achieved.
- **`behavior_check` (Behavior Check):** Checks whether expected workflow behavior was followed.
- **`skill_efficiency` (Tool Productivity):** Measures tool-call productivity; this is the legacy wire identifier, not a routing score.
- **`token_efficiency` (Token Efficiency):** Uses actual uncached prompt plus completion token usage, contributing 50% of Efficiency.

### Comparisons, usage, and thresholds

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Scores are rounded to one decimal, with additional precision near thresholds. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. The token-only Efficiency comparison uses only Token Efficiency because full dimension scores use different evaluator sources.

The Token Usage table reports actual Tier 3 usage for each observed agent/case pair in both conditions. Total tokens are prompt + completion; prompt includes cached reads, which are not counted twice. Efficiency instead uses (prompt - cached) + completion. Delta is with-skill minus without-skill usage; Change is 100 × (with - without) / without, so negative values mean fewer tokens. Coverage records observed attempts and is never estimated; N/A comparisons include a reason.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL. The 50% attempt pass threshold is a separate per-task gate, not the dimension threshold. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 80.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 91.7% → 62.5% (-29.2 points) |
| Correctness | 96.7% → 100.0% (+3.3 points) |
| Discoverability | 91.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 87.9% → 90.6% (+2.7 points) |
| Efficiency | 59.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 79.7% → 85.8% (+6.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
