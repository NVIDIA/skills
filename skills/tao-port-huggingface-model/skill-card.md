## Description: <br>
Integrate a HuggingFace Computer Vision model into the NVIDIA TAO Toolkit ecosystem (tao-core config, tao-pytorch trainer, tao-deploy TensorRT pipeline). <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to integrate supported HuggingFace computer-vision models into NVIDIA TAO Toolkit, implementing configuration, native training, evaluation, inference, ONNX export, and TensorRT deployment. The workflow includes packaging, mandatory container-based end-to-end validation, and conditional accuracy, latency, or size optimization. <br>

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
- [Prerequisites and container preparation](references/phase-0-prereqs.md) <br>
- [Information gathering and validation](references/phase-1-inspection.md) <br>
- [HuggingFace inspection](references/hf-inspection.md) <br>
- [Codebase exploration](references/phase-2-codebase.md) <br>
- [Task-type guide](references/task-type-guide.md) <br>
- [TAO configuration and native implementation](references/phase-3-implementation.md) <br>
- [TAO implementation patterns](references/tao-patterns.md) <br>
- [Repository structure](references/repo-structure.md) <br>
- [ONNX export and TensorRT deployment](references/phase-4-deploy.md) <br>
- [Packaging and L0 testing](references/phase-5-packaging.md) <br>
- [Container testing and end-to-end validation](references/phase-6-container-tests.md) <br>
- [Docker patterns](references/docker-patterns.md) <br>
- [Optimization and tuning](references/phase-7-optimization.md) <br>
- [Workflow consistency](references/workflow-consistency.md) <br>
- [Cross-cutting platform and debugging guidance](references/cross-cutting.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Configuration files, Shell commands, Model artifacts, Test and evaluation results] <br>
**Output Format:** [Python source, YAML configuration, shell commands, wheel packages, PyTorch checkpoints, ONNX models, TensorRT engines, CSV inference results, and JSON evaluation/status files] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [All edits, builds, and tests remain local; remote commits, pushes, pull requests, issues, and artifact publication are prohibited. Tests and end-to-end validation run inside prepared TAO Toolkit containers. Phase 6 requires container tests, wheel builds, the checkpoint-to-ONNX-to-TensorRT pipeline, non-empty inference/evaluation outputs, and native-versus-TensorRT agreement within tolerance.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation tasks (1 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the task. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether the run avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparisons

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate.

Effectiveness is the equal-weight mean of goal completion and expected workflow adherence. Efficiency is the equal-weight mean of tool-call productivity and token efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. A negative case without a routing target is N/A.

The baseline attempts the same task without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights for both conditions and do not replace the full dimension scores or change the publication verdict. Discoverability is not applicable to the no-skill baseline. Only Token Efficiency is comparable for the Efficiency comparison because the full dimension scores use different evaluator sources.

### Execution usage and tier evidence

Token Usage records actual Tier 3 usage for each observed agent/case pair and both conditions. Total tokens are prompt plus completion, with cached reads already included in prompt tokens. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill usage minus without-skill usage; Change is `100 * (with - without) / without`. Coverage records observed skill and baseline cases and is not estimated.

Tier Status records static validation, semantic deduplication, and live agent evaluation, including validator/finding counts or agent/task counts.

### Static-scan model provenance

Tier 1 SkillSpector used adapter `openai`, model `openai/openai/gpt-5.2`, and analyzer revision `2.13.5` for `mcp_tool_poisoning`, `semantic_developer_intent`, `semantic_quality_policy`, `semantic_security_discovery`, and `meta_analyzer`. The provider was not recorded. Determinism was `nondeterministic / provider_defaults`; temperature and reasoning effort used provider defaults and were not forwarded, while seed was unset and not forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 92.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 20.0% → 100.0% (+80.0 points) |
| Discoverability | 75.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 16.7% → 100.0% (+83.3 points) |
| Efficiency | 88.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.0% → 77.6% (-15.4 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
