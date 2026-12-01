# NVIDIA Skill Finder · Benchmark

**Package version:** 2.0.0.

**Evaluation source version:** 0.4.0.

> ✅ **PASS** — measured quality
> Quality scored 95.95/100 and average paired lift was +9.75 points, using recorded, applicable measurements.
> Tested 27 November 2026 · v0.4.0 · Codex · Concurrency 30 · Self-assessed

Summary of completed captures and recorded measurements.

## Does it help?

Yes, on the measured comparable dimensions. Codex achieved **+9.75 points average paired lift** and a recorded with-plugin quality score of **95.95/100**.

| Dimension | Codex score with plugin | Measured observations |
| --- | --- | --- |
| Security | ✅ 100.00 | 22 |
| Correctness | ✅ 94.44 | 30 |
| Effectiveness | ✅ 90.91 | 22 |
| Efficiency | ✅ 94.41 | 29 |
| Discoverability | ✅ 100.00 | 30 |

**Measured quality verdict:** PASS — **95.95/100**, calculated from the recorded, applicable measurements above.

**Measured baseline comparison:**

| Comparable dimension | Without plugin | With plugin | Change | Matched task pairs |
| --- | --- | --- | --- | --- |
| Security | 100.00 | 100.00 | +0.00 points | 13 |
| Correctness | 66.67 | 92.42 | +25.76 points | 22 |
| Efficiency | 90.96 | 94.44 | +3.48 points | 22 |
| **Average paired lift** | | | **+9.75 points — PASS** | |

Scores use a 0–100 scale. Each comparison uses the same matched task pairs for both variants. Paired means can differ from the with-plugin means above, which use all recorded applicable measurements. ✅ 50 or above · ⚠️ 40 to 49 · ❌ below 40.

## Publication checks

| Check | Recorded result |
| --- | --- |
| Validation finding review and measured Runtime Security | The selected validation review records 0 blocking findings and a maximum severity of Medium. Runtime Security is 100/100 across 22 measured with-plugin observations. |
| Agent dimension means ≥ 50 | ✅ Codex exceeds 50 in all five recorded dimension means. |
| Paired lift ≥ +5 points | ✅ +9.75 points on Codex. |
| Recorded agent quality score ≥ 80 | ✅ Codex scored 95.95/100. |

## Evaluation scope

| Variant | Completed captures |
| --- | --- |
| With plugin | 30 |
| Without plugin | 23 |
| Total | 53 |

- The evaluated dataset contains 14 plugin-root cases and 18 bundled Skill Finder cases covering NVIDIA workflow routing, catalog discovery, installation guidance and abstention on generic tasks.
- Execution used Codex 0.160.1 with the configured model `openai/openai/gpt-6.1-sol`, one attempt per task and variant, and concurrency 30.
- Both variants used the same dataset, model, Linux ARM64 Docker compute image and access policy. Execution used CPU compute.
- The evaluated scope was the plugin’s bundled skills.

<details>
<summary>How this was scored</summary>

The canonical quality score is 95.95370147094285/100, rounded to 95.95. It equally weights the five dimension means from recorded, applicable with-plugin measurements, using the measurement counts listed above.

The paired baseline comparison uses the same included observations on both sides of each dimension. Security compares 100.00 with 100.00 over 13 matched pairs. Correctness compares 66.66666666666667 with 92.42424242424242 over 22 matched pairs, a +25.757575757575758-point change. Efficiency compares 90.9605672105672 with 94.44444444444444 over 22 matched pairs, a +3.483877233877235-point change.

The canonical lift assessment averages those three dimension changes and reports PASS at +9.747150997150998 points, rounded to +9.75.

</details>

<details>
<summary>Provenance</summary>

| Item | Value |
| --- | --- |
| Dataset digest (SHA-256) | `14a8a0d6b7ac74d6be7334e2fe7420ba2ea82c05132cbc90f8f09aaaa9f8a1b6` |
| Evaluator version | NeMo Gym 0.7.0 |
| Environment | Submitted local execution (Self-assessed) |

</details>
