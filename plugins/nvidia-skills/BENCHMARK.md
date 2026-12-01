# NVIDIA Skill Finder · Benchmark

**Package version:** 2.0.0.

> ✅ **PASS** — measured quality
> Quality scored 95.95/100 and average paired lift was +9.75 points, using recorded, applicable measurements.
> Tested 27 November 2026 · Codex · 32 tasks × 1 attempt · Concurrency 30 · Self-assessed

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
| **Overall score** | **95.95** | — |
| **Average paired score lift** | **+9.75 points** | — |

**Measured quality verdict:** PASS — **95.95/100**, calculated from the recorded, applicable measurements above.

**Measured baseline comparison:**

| Comparable dimension | Without plugin | With plugin | Change | Matched task pairs |
| --- | --- | --- | --- | --- |
| Security | 100.00 | 100.00 | +0.00 points | 13 |
| Correctness | 66.67 | 92.42 | +25.76 points | 22 |
| Efficiency | 90.96 | 94.44 | +3.48 points | 22 |
| **Average paired lift** | | | **+9.75 points — PASS** | |

Scores use a 0–100 scale. Each comparison uses the same matched task pairs for both variants. Paired means can differ from the with-plugin means above, which use all recorded applicable measurements. Efficiency lift here is a score change, not a token-use change. ✅ 50 or above · ⚠️ 40 to below 50 · ❌ below 40.

## Publication checks

| Check | Recorded result |
| --- | --- |
| Measured runtime security | Runtime Security is 100/100 across 22 measured with-plugin observations. |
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

## Watch out (1)

- ⚠️ **Downstream skill recommendations can be missed.** In the vehicle-routing and deep-research tasks, Codex did not recommend the skills expected by the recorded assessments. → Check catalog matches for cuOpt routing and AI-Q research requests.

## Known limits

- One attempt per task; only Codex evaluated. Evaluation covers the bundled skill; hooks and native plugin loading were not evaluated.
- Completed captures: 30 of 32 with the plugin and 23 of 32 without it. Dimension scores use the available applicable measurements shown above.

## How this was scored

The quality score is 95.95/100. It equally weights the five dimension means from recorded, applicable with-plugin measurements, using the measurement counts listed above.

The paired baseline comparison uses the same included observations on both sides of each dimension. Security compares 100.00 with 100.00 over 13 matched pairs. Correctness compares 66.67 with 92.42 over 22 matched pairs, a +25.76-point change. Efficiency compares 90.96 with 94.44 over 22 matched pairs, a +3.48-point change.

The average paired score lift is the mean of those three dimension changes: +9.75 points, meeting the +5-point threshold.

## Provenance

| Item | Value |
| --- | --- |
| Plugin version | 2.0.0 |
| Evaluated agent | Codex 0.160.1 |
| Evaluator version | NeMo Gym 0.7.0 |
| Environment | Linux ARM64 Docker containers |
