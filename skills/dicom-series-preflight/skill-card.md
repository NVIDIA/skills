## Description: <br>
Runs a header-only preflight of one DICOM series folder before conversion or inference, checking series count, orientation, spacing, shape, transfer syntax, frame count, and standard PHI tags and emitting JSON findings with a pass, warn, or fail verdict for engineering use, not de-identification or clinical clearance. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to check one DICOM series before conversion or inference and identify header-level geometry, consistency, and standard-tag PHI issues. It is not for clinical deployment, regulatory de-identification, autonomous diagnosis, or production ingestion without a vetted converter. <br>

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
- [Skill instructions and limitations](SKILL.md) <br>
- [Skill manifest](skill_manifest.yaml) <br>
- [Output schema](validators/output_schema.json) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Files] <br>
**Output Format:** [JSON preflight findings on stdout; synthetic DICOM files when a fixture generator is invoked] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [JSON includes inventory, orientation axcodes, PHI flags, findings, and preflight.verdict (pass, warn, or fail). The preflight does not decode pixels, inspect private tags, or detect burnt-in PHI. Populated PHI tags require de-identification before sharing; failed orientation requires holding downstream segmentation and confirming source geometry. Fixture generation writes synthetic series to a chosen writable directory.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
3 evaluation tasks (3 positive) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? Equal-weight goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? Equal-weight tool-call productivity and token efficiency. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals present in this run

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity; this is a legacy wire id, and routing is scored under Discoverability.
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and comparison definitions

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; it does not override the overall verdict gate.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision near thresholds. Uplift is the difference between displayed scores, in percentage points.
- Shared-source comparisons use identical signals and weights across conditions and do not replace full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline; only Token Efficiency is comparable for the Efficiency comparison.
- Token Usage reports actual Tier 3 prompt plus completion tokens, including cached reads in prompt tokens without adding them twice. The Efficiency score uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, so negative values mean fewer tokens. Coverage records observed agent/case attempts and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 86.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 66.7% → 100.0% (+33.3 points) |
| Correctness | 66.7% → 100.0% (+33.3 points) |
| Discoverability | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 44.4% → 72.2% (+27.8 points) |
| Efficiency | 80.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.9% → 88.9% (+1.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
