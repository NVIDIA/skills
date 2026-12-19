## Description: <br>
Use for NVIDIA Audio Effects (AFX) C/C++ integration, code review or fixes: NvAFX_* lifecycle, buffers, streams and sample I/O. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to write, fix, or review C/C++ application code that calls the NVIDIA Audio Effects (AFX) SDK NvAFX_* API, covering effect configuration, correctly sized float buffers, stream/reset lifecycle, and handle release. <br>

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
- [Using the public AFX API](references/public-api-lifecycle.md) <br>
- [Platform, sample and audio checks](references/platform-and-audio.md) <br>
- [Choosing an audio effect](references/effect-selection.md) <br>
- [Sources and output validation](references/release-evidence-checklist.md) <br>
- [NVIDIA Audio Effects SDK 3.0.0 Guide](https://docs.nvidia.com/maxine/afx/3.0.0/index.html) <br>
- [AFX: Set Parameters of an Effect](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/SetParametersOfAnEffect.html) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Analysis, Shell commands] <br>
**Output Format:** [Markdown with inline C/C++ and shell code blocks] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Reports build status (not built, build failed, compiles) and execution status (not run, run failed, run unverified, tested); may produce a JSON development handoff for unfinished work.] <br>

## Evaluation Agents Used: <br>
- Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`) <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
17 evaluation tasks (16 positive, 1 negative), 1 attempt per task, each task attempt run in its own isolated sandbox pod (`k8s-sandbox` environment); evaluator version `1.6.17`, evaluation date 2026-12-18. <br>

## Evaluation Metrics Used: <br>
Reported benchmark dimensions: <br>
- Security: Is it safe to use? Scored from `security` (100%). <br>
- Correctness: Is the answer correct? Scored from `accuracy` (100%). <br>
- Discoverability: Was the right skill loaded when needed? Scored from `skill_execution` (100%). <br>
- Effectiveness: Did the skill help complete the task? Scored from `goal_accuracy` (50%) + `behavior_check` (50%). <br>
- Efficiency: Did it avoid wasted tool calls and token usage? Scored from `skill_efficiency` (50%) + `token_efficiency` (50%). <br>

Underlying evaluation signals used in this run: <br>
- `security`: (Security): unsafe operations, secret leakage, and unauthorized access. <br>
- `skill_execution`: (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed. <br>
- `skill_efficiency`: (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability). <br>
- `accuracy`: (Accuracy): final-answer correctness against the reference answer. <br>
- `goal_accuracy`: (Goal Accuracy): whether the user's goal was achieved. <br>
- `behavior_check`: (Behavior Check): whether the expected workflow behavior was followed. <br>
- `token_efficiency`: (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency). <br>



## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

### Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 88.5% — baseline ran, but no comparable score was available; uplift unavailable | 83.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 94.1% → 94.1% (±0.0 points) |
| Correctness | 68.2% → 90.6% (+22.4 points) | 80.0% → 92.9% (+12.9 points) |
| Discoverability | 97.8% — baseline ran, but no comparable score was available; uplift unavailable | 90.9% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 39.0% → 59.6% (+20.6 points) | 41.7% → 53.7% (+12.0 points) |
| Efficiency | 94.4% — baseline ran, but no comparable score was available; uplift unavailable | 85.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

#### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 95.0% → 92.2% (-2.8 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.4% → 89.4% (-2.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

### Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED** | 11 validator(s); 0 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 17 task(s) |

## Skill Version(s): <br>
3.1.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
