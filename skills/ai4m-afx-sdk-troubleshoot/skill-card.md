## Description: <br>
Use to diagnose NVIDIA AFX setup, loader, API, audio and performance failures; chat-only hypotheses, user-run checks and retry/verification plans. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
CC-BY-4.0 AND Apache-2.0 <br>
## Use Case: <br>
Developers and engineers integrating the NVIDIA Audio Effects (AFX) SDK use this skill to locate the first failing AFX stage (extraction/build, library loading, effect creation, parameters, model load, Run or output) from NvAFX_Status codes, logs and configs, and to plan the smallest authorized repair with retry and verification steps. <br>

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
- [NVIDIA Audio Effects SDK 3.0 documentation](https://docs.nvidia.com/maxine/afx/3.0.0/index.html) <br>
- [Set Parameters of an Effect (AFX 3.0)](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/SetParametersOfAnEffect.html) <br>
- [Windows AFX SDK Release Readiness](https://docs.nvidia.com/maxine/afx/3.0.0/WindowsAFXSDK/ReleaseReadiness.html) <br>
- [acquisition-and-environment.md](references/acquisition-and-environment.md) <br>
- [platform-and-audio.md](references/platform-and-audio.md) <br>
- [public-api-lifecycle.md](references/public-api-lifecycle.md) <br>
- [effect-selection.md](references/effect-selection.md) <br>
- [release-evidence-checklist.md](references/release-evidence-checklist.md) <br>
- [handoff-contract.md](references/handoff-contract.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Shell commands, Configuration instructions, Files] <br>
**Output Format:** [Markdown with inline shell code blocks; optional JSON handoff record] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Commands and logs are sanitized (usernames, private paths and credential values redacted); unperformed checks are labeled; paused work returns a schema_version 1 JSON handoff with SHA-256 file identities.] <br>

## Evaluation Agents Used: <br>
- Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`) <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
11 evaluation tasks (10 positive, 1 negative), 1 attempt per task, each task attempt in its own isolated sandbox pod (`k8s-sandbox` environment); dataset digest `sha256:bdec8631df99c115f24c5615e4d73755b110c6d69eb8711b1548ce75e5b4293e`; evaluator version `1.6.17`; evaluation date 2026-12-18. <br>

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
- `skill_efficiency`: Tool Productivity: tool-call productivity (legacy wire id; routing is scored under Discoverability). <br>
- `accuracy`: Accuracy: final-answer correctness against the reference answer. <br>
- `goal_accuracy`: Goal Accuracy: whether the user's goal was achieved. <br>
- `behavior_check`: Behavior Check: whether the expected workflow behavior was followed. <br>
- `token_efficiency`: Token Efficiency: actual uncached prompt plus completion usage (50% of Efficiency). <br>



## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

### Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | Not available | 84.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | Not available | 100.0% → 100.0% (±0.0 points) |
| Correctness | Not available | 87.3% → 92.7% (+5.4 points) |
| Discoverability | Not available | 93.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | Not available | 56.1% → 60.6% (+4.5 points) |
| Efficiency | Not available | 75.2% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 90.6% → 89.3% (-1.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

### Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 2 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 11 task(s) |

## Skill Version(s): <br>
3.1.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
