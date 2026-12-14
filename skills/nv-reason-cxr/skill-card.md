## Description: <br>
Used for command-shape or live NV-Reason-CXR chest X-ray reasoning smoke tests, not for diagnosis or clinical reporting. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this wrapper for deterministic fixture checks and local or hosted chest X-ray model inference smoke tests. It is research and engineering tooling only, not validated for clinical diagnosis, treatment, triage, patient-facing reporting, or regulatory use; live inference also requires compliance with the model weights' NVIDIA OneWay Noncommercial License Agreement. <br>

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
- [Skill instructions and runtime requirements](SKILL.md) <br>
- [Runtime manifest and validation gates](skill_manifest.yaml) <br>
- [Output JSON schema](validators/output_schema.json) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [JSON, Model response text, Files] <br>
**Output Format:** [JSON on stdout containing image metadata, prompt, model ID, runtime mode, response text, and known limitations; user-facing text preserves the model's answer section.] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Generated JSON fixtures require an explicit output directory for the temporary synthetic PNG; direct PNG/JPEG runs create no default output directory and write no clinical report files. Local generation defaults to 2048 new tokens, with truncation recorded in the result. Mock responses verify wrapper behavior, not model inference.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Overall:** The benchmark's aggregate result; its verdict is PASS only when every configured dimension passes for at least one supported agent. Lift is diagnostic and does not override this gate.
- **Security:** Checks whether the skill is safe to use; `security` supplies 100% of this dimension.
- **Correctness:** Checks whether the answer is correct; `accuracy` supplies 100%.
- **Discoverability:** Checks whether the right skill was loaded when needed; `skill_execution` supplies 100%. It is not applicable to a no-skill baseline because no installed skill exists to discover.
- **Effectiveness:** Checks whether the skill helped complete the task; equal weights of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Checks whether tool calls and token usage were productive; equal weights of `skill_efficiency` (50%) and `token_efficiency` (50%). N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Only Token Efficiency is comparable across the baseline and skill conditions in this run; full Efficiency scores use different evaluator sources.

### Underlying signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks adherence to the expected workflow behavior.
- `skill_efficiency`: Measures tool-call productivity; this is the legacy wire ID, not a routing measure. Positive-case routing is scored under Discoverability; a negative case without a routing target is N/A.
- `token_efficiency`: Uses actual uncached prompt plus completion token usage and contributes 50% of Efficiency.

### Thresholds and comparison conventions
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with extra precision for threshold-adjacent values; uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the verdict.

### Token usage measures
Token totals are prompt plus completion; prompt includes cached reads, which are not added twice. Efficiency uses `(prompt - cached) + completion`. Token Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed agent/case pairs in each condition and is never estimated; unavailable comparisons include a reason. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 91.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 70.0% → 100.0% (+30.0 points) |
| Discoverability | 87.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 31.3% → 75.0% (+43.7 points) |
| Efficiency | 95.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.0% → 90.4% (-1.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
