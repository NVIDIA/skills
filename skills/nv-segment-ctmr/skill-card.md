## Description: <br>
Runs NV-Segment-CTMR on CT or MRI NIfTI volumes and records label-map evidence, not for clinical interpretation. <br>

This skill is for research and development only. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to run the upstream MONAI segmentation bundle on CT_BODY, MRI_BODY, or already preprocessed MRI_BRAIN volumes and collect engineering verification evidence. It is not for clinical interpretation, production deployment, autonomous diagnosis, or regulatory submission. <br>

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
- [Skill usage, prerequisites, and limitations](SKILL.md) <br>
- [Skill manifest](skill_manifest.yaml) <br>
- [Fixtures](fixtures/README.md) <br>
- [Output validation schema](validators/output_schema.json) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Files, Analysis] <br>
**Output Format:** [NIfTI segmentation label map and JSON evidence] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Outputs are written under the caller-provided run directory. Evidence records input geometry, output mask path, observed and unexpected label IDs, per-class voxel counts and physical volumes, runtime, upstream command, model inventory, and geometry checks. An optional ground-truth path is recorded without computing Dice; CT-body anatomy plausibility and optional Dice/IoU checks are delegated to the paired verifier. Outputs are engineering evidence, not clinically meaningful results.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
2 evaluation tasks (2 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

- **Overall:** The benchmark reports an overall score and a publication verdict. Its verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override this gate. The report does not specify an overall-score aggregation formula.
- **Security:** Whether the skill is safe to use; scored entirely from `security` (100%).
- **Correctness:** Whether the answer is correct; scored entirely from `accuracy` (100%).
- **Discoverability:** Whether the right skill was loaded when needed; scored entirely from `skill_execution` (100%). It is not applicable to a no-skill baseline because no installed skill can be discovered.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of goal completion (`goal_accuracy`, 50%) and expected workflow adherence (`behavior_check`, 50%).
- **Efficiency:** Whether the workflow avoided wasted tool calls and token usage; 50% tool-call productivity (`skill_efficiency`) and 50% `token_efficiency`. Positive-case routing belongs to Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

### Signals measured in this run

- `security` (Security): Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Thresholds and comparison definitions

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The separate 50% attempt pass threshold is a per-task gate. Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or alter the publication verdict.

### Token usage measures

Reported total tokens are prompt plus completion; prompt tokens include cached reads, so cached tokens are not added twice. Efficiency uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill tokens. Change is `100 * (with - without) / without`; a negative value means fewer tokens. Coverage records observed agent/case pairs and is never estimated; N/A comparisons include their reason.

### Tier 1 analyzer provenance

The Tier 1 scan used adapter `openai`, model `openai/openai/gpt-5.2`, and analyzer revision `2.13.5` for `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. Provider was not recorded; determinism was `nondeterministic / provider_defaults`. Temperature and reasoning effort used provider defaults and were not forwarded; seed was unset and not forwarded. These are scan analyzers, not additional live task agents. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 90.0% → 90.0% (±0.0 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 56.3% → 56.3% (±0.0 points) |
| Efficiency | 82.6% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.1% → 90.2% (+1.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
