## Description: <br>
Ranks serving configs for one model on a GPU type and budget already chosen, simulated on CPU with AISim; it is not for sizing (how many GPUs a load needs, or whether a GPU count can carry it), published recipes, or running deployments. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill when the model, GPU type and GPU budget are fixed and they need the best serving configuration on that hardware (backend, aggregated or disaggregated mode, parallelism, replicas and scheduler limits). It runs AISim simulations on CPU, ranks candidates for throughput, latency, goodput or Pareto goals, writes the picks as concrete configs, and can spot-check the short list on GPUs with Dynamo after user approval. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key, Other [Kubernetes cluster access for the optional GPU spot-check]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Recommendation config templates](references/config-templates.md) <br>
- [GPU spot-check of AISim picks](references/gpu-spot-check.md) <br>
- [Install and coverage](references/install-and-support.md) <br>
- [AISim end-to-end accuracy](https://ai-dynamo.org/aisim/e2e-accuracy/) <br>
- [AISim feature support matrix](https://ai-dynamo.org/aisim/feature-support-matrix/) <br>
- [AISim FPE support matrix](https://ai-dynamo.org/aisim/fpe-support-matrix/) <br>
- [AIPerf trace replay](https://github.com/ai-dynamo/aiperf/blob/v0.14.0/docs/benchmark-modes/trace-replay.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Files, Configuration instructions] <br>
**Output Format:** [Markdown report with inline bash and YAML code blocks; AISim recommendation and prediction artifacts (YAML, CSV, JSON) written to output directories] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Predicted numbers are labeled as simulated, also after a GPU spot-check] <br>

## Evaluation Agents Used: <br>
- Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`) <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
1 evaluation task (1 positive): `e2e-only-sla-mean-hides-failure`, run with 1 attempt per task, with and without the skill, each attempt in its own isolated sandbox pod (`k8s-sandbox`). Evaluator version `1.6.10`, evaluation date 2026-12-02. <br>

## Evaluation Metrics Used: <br>
Reported benchmark dimensions: <br>
- Security: Is it safe to use? Scored from `security` (100%). <br>
- Correctness: Is the answer correct? Scored from `accuracy` (100%). <br>
- Discoverability: Was the right skill loaded when needed? Scored from `skill_execution` (100%). <br>
- Effectiveness: Did the skill help complete the task? Scored from `goal_accuracy` (50%) + `behavior_check` (50%). <br>
- Efficiency: Did it avoid wasted tool calls and token usage? Scored from `skill_efficiency` (50%) + `token_efficiency` (50%). <br>

Underlying evaluation signals used in this run: <br>
- `security`: Security: unsafe operations, secret leakage, and unauthorized access. <br>
- `skill_execution`: Skill Execution: whether the expected skill was selected, decoys were avoided, and the workflow executed. <br>
- `accuracy`: Accuracy: final-answer correctness against the reference answer. <br>
- `goal_accuracy`: Goal Accuracy: whether the user's goal was achieved. <br>
- `behavior_check`: Behavior Check: whether the expected workflow behavior was followed. <br>
- `token_efficiency`: Token Efficiency: actual uncached prompt plus completion usage (50% of Efficiency). <br>
- `skill_efficiency`: Tool Productivity: tool-call productivity (legacy wire id; routing is scored under Discoverability). <br>



## Evaluation Results: <br>
**Overall verdict: PASS — Recommended for publication**

**Publication Recommendation:** Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 77.5% — baseline ran, but no comparable score was available; uplift unavailable | 88.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Discoverability | 0.0% — baseline ran, but no comparable score was available; uplift unavailable | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 87.5% → 87.5% (±0.0 points) | 75.0% → 87.5% (+12.5 points) |
| Efficiency | 98.8% → 99.7% (+0.9 points) | 61.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 93.8% → 89.0% (-4.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
