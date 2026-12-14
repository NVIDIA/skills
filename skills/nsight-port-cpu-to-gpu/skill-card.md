## Description: <br>
Guide an agent through GPU-accelerating a codebase: setup interview, flavor-specific translation (Fortran OpenACC, Fortran OpenMP, C++ CUDA, C++ Kokkos), and NVIDIA Nsight Systems (nsys) profile-guided orchestration. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache 2.0 <br>
## Use Case: <br>
Developers and engineers porting HPC applications (Fortran or C++) to GPU use it to run a setup interview, profile with Nsight Systems, and translate and verify code with OpenACC, OpenMP, CUDA, or Kokkos. <br>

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
- [Setup guide](references/setup-guide.md) <br>
- [Verification guide](references/verification-guide.md) <br>
- [Coverage set guide](references/coverage-set-guide.md) <br>
- [Skill feedback log](references/skill-feedback-log.md) <br>
- [NVIDIA Nsight Developer Tools](https://developer.nvidia.com/tools-overview) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Shell commands, Files, Analysis] <br>
**Output Format:** [Markdown with source code edits, build scripts, and JSON progress files] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [None] <br>

## Evaluation Agents Used: <br>
- Claude Code (`aws/anthropic/bedrock-claude-sonnet-5-5`) <br>
- Codex (`openai/openai/gpt-6-luna`) <br>



## Evaluation Tasks: <br>
21 evaluation tasks (18 positive, 3 negative), 1 attempt per task, each in an isolated sandbox pod. <br>

## Evaluation Metrics Used: <br>
Reported benchmark dimensions: <br>
- Security: Is it safe to use? <br>
- Correctness: Is the answer correct? <br>
- Discoverability: Was the right skill loaded when needed? <br>
- Effectiveness: Did the skill help complete the task? <br>
- Efficiency: Did it avoid wasted tool calls and token usage? <br>

Underlying evaluation signals used in this run: <br>
- `security`: unsafe operations, secret leakage, and unauthorized access. <br>
- `skill_execution`: whether the expected skill was selected, decoys were avoided, and the workflow executed. <br>
- `skill_efficiency`: tool-call productivity (legacy wire id; routing is scored under Discoverability). <br>
- `accuracy`: final-answer correctness against the reference answer. <br>
- `goal_accuracy`: whether the user's goal was achieved. <br>
- `behavior_check`: whether the expected workflow behavior was followed. <br>
- `token_efficiency`: actual uncached prompt plus completion usage (50% of Efficiency). <br>



## Evaluation Results: <br>
### Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 59.6% — baseline ran, but no comparable score was available; uplift unavailable | 77.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 100.0% → 100.0% (±0.0 points) |
| Correctness | 53.3% → 62.9% (+9.6 points) | 49.5% → 73.3% (+23.8 points) |
| Discoverability | 22.0% — baseline ran, but no comparable score was available; uplift unavailable | 77.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 22.4% → 35.1% (+12.7 points) | 29.3% → 51.4% (+22.1 points) |
| Efficiency | 77.8% — baseline ran, but no comparable score was available; uplift unavailable | 86.6% — baseline ran, but no comparable score was available; uplift unavailable |

Overall verdict: PASS — Recommended for publication

Publication Recommendation: Recommended for publication based on the completed evaluation evidence in this report.

### Comparison details

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 97.7% → 95.9% (-1.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.1% → 90.3% (-1.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

## Skill Version(s): <br>
6.0.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
