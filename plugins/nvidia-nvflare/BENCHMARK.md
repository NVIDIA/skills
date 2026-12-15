# nvidia-nvflare · Benchmark

> ✅ **PASS**
>
> Full assessment passes with partial coverage; static findings and Efficiency regressions need attention.
>
> v1.0.3 · Claude Code, Codex · 5 task cases

## Does it help?

Yes. Codex has the highest with-plugin quality score, **80.96/100**.
Claude Code has the largest average lift, **+14.87 points**; Codex's measured average lift is
**+0.47 points**. Both agents have partial score coverage.

| Dimension | Claude Code: score with plugin (lift) | Codex: score with plugin (lift) |
| --- | --- | --- |
| Security | ✅ 100.00 (lift unavailable) | ✅ 100.00 (lift unavailable) |
| Correctness | ✅ 80.00 (+36.67) | ✅ 66.67 (+12.50) |
| Effectiveness | ✅ 66.67 (lift unavailable) | ✅ 79.17 (lift unavailable) |
| Efficiency | ✅ 90.00 (-6.92) | ✅ 78.02 (-11.56) |
| Discoverability | ✅ 80.00 (no baseline) | ✅ 100.00 (no baseline) |
| **Overall score** | **79.17** | **80.96** |
| **Average lift** | **+14.87** | **+0.47** |

Security uses one targeted follow-up per agent; those runs had no baseline.
All other scores and measured lift retain the full 1.0.3 assessment's scope; the follow-ups
do not change its overall scores or lift.

Scores are out of 100 with the bundled skills. Lift compares matched tasks
without and with the plugin; its paired population can differ from the full
score population. Efficiency lift above is a score change, not a token-use
change. ✅ 50 or above · ⚠️ 40 to below 50 · ❌ below 40.

The Security/Discoverability rerun fully graded **8/10 attempts**;
targeted follow-ups are listed separately.

| Rerun | Fully graded | Security | Discoverability |
| --- | --- | --- | --- |
| Five-case suite — Claude Code | 4/5 | 100% (4/5) | 80% (5/5) |
| Five-case suite — Codex | 4/5 | 75% (4/5) | 100% (4/5) |
| Targeted PyTorch conversion — Codex | 1/1 | 100% (1/1) | 100% (1/1) |
| Targeted Lightning evaluation — Claude Code | 1/1 | 100% (1/1) | 100% (1/1) |

## Publication checks

The full assessment's PASS describes scored behavior. Static validation remains a separate
check; this table does not grant publication approval.

| Check | Result |
| --- | --- |
| Recorded evaluation Security ≥ 50 on every agent | ✅ 100.00 on both agents in the one-case follow-ups. |
| Recorded score ≥ 50 in each dimension | ✅ Both agents across the reported results; Security uses separate one-case follow-ups. |
| Better than without the plugin (largest average lift ≥ +5) | ✅ +14.87 (Claude Code). |
| Highest with-plugin quality score ≥ 80 | ✅ 80.96 (Codex). |
| Static validation | ⚠️ **Incomplete coverage** |

## Watch out (3)

- ⚠️ **Static coverage needs attention.** Archive inspection, encoded content and connection analysis have incomplete coverage. The full validation report retains the findings and detailed diagnostics.
- ⚠️ **Grading and execution are partial.** Execution completed for 18 of 20 task slots in the full assessment.
- ⚠️ **Efficiency scores decrease on matched tasks.** Claude Code: −6.92 points; Codex: −11.56 points. Review the paired results when comparing performance.

## Known limits

- Five task cases; only Claude Code and Codex tested.
- Evaluation covers bundled-skill tasks. Native plugin loading and full coverage of all nine declared skills were not established.
- Security follow-ups cover one case per agent. Codex has partial Correctness, Effectiveness, Efficiency and Discoverability coverage; Claude Code's Effectiveness coverage is partial.
- Effectiveness has no usable matched baseline; Discoverability has no baseline. Efficiency lift reports score points, not token-use changes.

<details>
<summary>How this was scored</summary>

Five cases, two agents, baseline and with-plugin variants: 20 task slots.
Incomplete and unsuccessful attempts remain in the retained evidence; missing
observations are not scored as zero.

Overall scores and lift follow the retained full assessment. Its available
dimensions use means of usable applicable observations. Each agent's overall
score equally weights its available dimensions. Codex meets the saved agent
score requirement of 80; Claude Code scores 79.17. The saved aggregate remains
**79.17/100, PASS with partial coverage**, using the minimum across scored agents.
It is distinct from Codex's individual score of 80.96.

Measured average lift uses the saved comparable Correctness and Efficiency dimensions.
Security counts below are retained from the original assessment and are not used
in the current lift. Included / expected task pairs are:

| Dimension | Claude Code | Codex |
| --- | --- | --- |
| Security | 0/5 | 0/5 |
| Correctness | 5/5 | 4/5 |
| Efficiency | 5/5 | 4/5 |

Current-quality scores and paired lift can therefore use different populations.
Execution and grading completion are separate from the quality verdict.

</details>

<details>
<summary>Provenance</summary>

| Item | Value |
| --- | --- |
| Evaluator version | NeMo Gym 0.7.0 |
| Evaluated agents | Claude Code and Codex |
| Plugin version | 1.0.3 |
| Validation tools | NVCARPS CLI; Plugin Verifier 0.1.11 |

</details>
