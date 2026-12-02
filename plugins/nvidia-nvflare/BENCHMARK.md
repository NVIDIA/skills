# nvidia-nvflare · Benchmark

> ✅ **PASS**
>
> Evaluation passes with partial coverage; static coverage needs attention.
>
> v1.0.2 · Claude Code, Codex · 5 task cases

## Does it help?

Yes. Codex has the highest with-plugin quality score, **87.71/100**,
and the largest average lift, **+28.13 points**. Claude Code's average lift is
**+13.54 points**. Both agents have partial score coverage.

| Dimension | Claude Code: score with plugin (lift) | Codex: score with plugin (lift) |
| --- | --- | --- |
| Security | ✅ 100.00 (+50.00) | ✅ 100.00 (+75.00) |
| Correctness | ✅ 66.67 (+12.50) | ✅ 79.17 (+25.00) |
| Effectiveness | ✅ 61.11 (lift unavailable) | ✅ 75.00 (lift unavailable) |
| Efficiency | ✅ 70.31 (-21.88) | ✅ 84.38 (-15.63) |
| Discoverability | ✅ 75.00 (lift not applicable) | ✅ 100.00 (lift not applicable) |
| **Overall score** | **74.62** | **87.71** |
| **Average lift** | **+13.54** | **+28.13** |

Scores are out of 100 with the bundled skills. Lift compares matched tasks
without and with the plugin; its paired population can differ from the full
score population. Efficiency lift above is a score change, not a token-use
change. ✅ 50 or above · ⚠️ 40 to below 50 · ❌ below 40.

## Publication checks

Evaluation PASS describes scored behavior. Static validation remains a separate
check; this table does not grant publication approval.

| Check | Result |
| --- | --- |
| Reviewed evaluation Security ≥ 50 on every agent | ✅ 100.00 on both agents; partial coverage. |
| At least one agent passes every dimension (≥ 50) | ✅ Codex. |
| Better than without the plugin (largest average lift ≥ +5) | ✅ +28.13 (Codex). |
| Highest with-plugin quality score ≥ 80 | ✅ 87.71 (Codex). |
| Static validation | ⚠️ **Incomplete coverage** |
| Source analysis | 178 files represented; 3,148 check records completed. |
| External scanners | ✅ Gitleaks, Bandit and Semgrep completed. |

## Watch out (3)

- ⚠️ **Static coverage needs attention.** Archive inspection, encoded content and connection analysis have incomplete coverage. The full validation report retains the findings and detailed diagnostics.
- ⚠️ **Grading and execution are partial.** Execution completed for 16 of 20 task slots; 14 of 20 were fully graded.
- ⚠️ **Efficiency is lower than baseline.** Claude Code: -21.88 points; Codex: -15.63 points.

## Known limits

- Five task cases; only Claude Code and Codex tested.
- Evaluation covers bundled-skill tasks. Native plugin loading and full coverage of all nine declared skills were not established.
- Both agents have partial score coverage in all five dimensions.

<details>
<summary>How this was scored</summary>

Five cases, two agents, baseline and with-plugin variants: 20 task slots.
Incomplete and unsuccessful attempts remain in the retained evidence; missing
observations are not scored as zero.

Scores follow the reviewed assessment. Security scores reflect two reviewed
filesystem exceptions. Lift is calculated from matching
usable records in the supplied evaluation. Security and the other
dimensions use means of usable applicable observations. Each agent's overall
score equally weights its available dimensions. Codex meets the saved agent
score requirement of 80; Claude Code scores 74.62. The reviewed aggregate is
**74.62/100, PASS with partial coverage**, using the minimum across scored agents.
It is distinct from Codex's individual score of 87.71.

Average lift uses the comparable Security, Correctness and Efficiency
dimensions. Missing, errored, inapplicable and partial grades are excluded.
Included / expected task pairs are:

| Dimension | Claude Code | Codex |
| --- | --- | --- |
| Security | 2/5 | 4/5 |
| Correctness | 4/5 | 4/5 |
| Efficiency | 4/5 | 4/5 |

Current-quality scores and paired lift can therefore use different populations.
Execution and grading completion are separate from the quality verdict.

</details>

<details>
<summary>Provenance</summary>

| Item | Value |
| --- | --- |
| Evaluator version | NeMo Gym 0.7.0 |
| Evaluated agents | Claude Code and Codex |
| Plugin version | 1.0.2 |
| Validation tools | CLI 1.3.1437; Plugin Verifier 0.1.10 |

</details>
