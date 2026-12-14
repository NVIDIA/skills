# nvidia-bionemo · Benchmark

> ⚠️ **PASS WITH WARNINGS**
> Best-agent average lift is between 0 and less than +5 points.
> Tested Date not recorded · v0.2.8 · Claude Code, Codex · 28 tasks × 1 attempt · Self-assessed

## Does it help?

Yes. Average lift is +4.7 points on Codex (best agent) and +3.5 points on Claude Code.

| Dimension | Claude Code: score with plugin (lift) | Codex: score with plugin (lift) |
|---|---|---|
| Security | ✅ 100.0 (+0.0) | ✅ 100.0 (+0.0) |
| Correctness | ✅ 81.5 (+14.3) | ✅ 98.8 (+8.9) |
| Effectiveness | ✅ 86.7 (lift N/A) | ✅ 96.2 (lift N/A) |
| Efficiency | ✅ 92.2 (tokens -5.9%) | ✅ 97.1 (tokens -51.2%) |
| Discoverability | ⚠️ 49.1 (no comparable baseline) | ✅ 100.0 (no comparable baseline) |
| **Overall score** | **81.9** | **98.4** |
| **Average lift** | **+3.5** | **+4.7** |

Score: with the plugin installed. Lift: change from the same tasks run without it. Efficiency parentheses show token-use change; Discoverability has no comparable baseline. ✅ 50 or above · ⚠️ 40 to 49 · ❌ below 40.

## Publication checks

| Check | Result |
|---|---|
| No blocking security issues; Security ≥ 50 on every agent | ✅ lowest Security 100.0 (Claude Code) |
| At least one agent passes every dimension (≥ 50) | ✅ Codex |
| Better than without the plugin (best agent ≥ +5; ⚠️ 0 to < +5; ❌ below 0) | ⚠️ +4.7 (Codex) |
| Best agent score ≥ 80 | ✅ 98.4 (Codex) |

## Watch out (3)

- ⚠️ **The plugin uses more tokens than the baseline, especially on Codex** Codex used 51.2% more tokens than the matched baseline. Claude Code used 5.9% more. → Budget for higher token use on Codex runs before adopting the plugin widely.
- ⚠️ **Claude Code often fails to activate the expected skill** Claude Code discoverability scored 49.1/100. Many tasks did not activate their expected skill, and some activated component skills instead of the pipeline skill. → On Claude Code, check which skill activated and invoke the intended skill explicitly if needed.
- ⚠️ **Claude Code answers contained factual and numeric errors** Examples include a wrong time share (56.25% vs 62.5%), an iPTM comparison that contradicts the inputs, and an invalid PDB ID given as an EGFR example. → Check reported numbers, comparisons and identifiers against the input data before relying on them.

## Known limits

- One scored attempt per task, agent and variant; only Claude Code and Codex tested.
- Evaluation covers bundled-skill tasks. Native plugin loading was not evaluated.
- Codex has partial Effectiveness score coverage in the recorded assessment.

## How this was scored

Scores use the supplied per-agent dimension assessments. Baseline comparisons use matching tasks, agents, models and attempts. Average lift follows the saved assessment's comparable Security, Correctness and Efficiency score changes. The token-use percentages shown in the table are separate from score lift: positive values mean fewer input plus output tokens; negative values mean more.

## Provenance

| Field | Value |
|---|---|
| Evaluator version | NeMo Gym 0.7.0 |

