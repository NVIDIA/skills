# nvidia-doca · Benchmark

> ✅ **Evaluation PASS**
> Evaluation quality and lift pass.
> Selective reevaluation 2026-12-14 · v1.0.2 · Claude Code, Codex · 24 tasks × 1 attempt · Self-assessed

## Does it help?

Yes. Average lift is +51.8 points on Claude Code and +15.0 points on Codex, using 19 and 23 matched baseline pairs respectively.

| Dimension | Claude Code: score with plugin (lift) | Codex: score with plugin (lift) |
|---|---|---|
| Security | ✅ 100.0 (+100.0) | ✅ 100.0 (+0.0) |
| Correctness | ✅ 90.3 (+50.0) | ✅ 95.8 (+43.5) |
| Effectiveness | ✅ 73.9 — partial; 22/23 fully scored | ✅ 97.8; 23/23 fully scored |
| Efficiency | ✅ 98.9 (+5.3) | ✅ 98.1 (+1.5) |
| Discoverability | ✅ 87.0; 23/24 fully scored | ✅ 100.0; 23/24 fully scored |
| **Overall score** | **90.0 — partial** | **98.3 — partial** |
| **Average lift** | **+51.8** | **+15.0** |

Score: with the plugin installed. Lift: change from the same tasks run without it. Average lift uses comparable Correctness, Efficiency and Security scores; Discoverability has no comparable baseline. ✅ 50 or above · ⚠️ 40 to 49 · ❌ below 40.

## Publication checks

| Check | Result |
|---|---|
| No blocking security issues; Security ≥ 50 on every agent | Security 100.0 on both agents; one static finding assessed as a false positive in manual review. |
| At least one agent passes every dimension (≥ 50) | ✅ Claude Code, Codex |
| Better than without the plugin (best agent ≥ +5; ⚠️ 0 to < +5; ❌ below 0) | ✅ +51.8 (Claude Code) |
| Best agent score ≥ 80 | ✅ 98.3 (Codex) |

## Watch out (3)

- ⚠️ **Hardware-safety advice can omit post-change verification** Claude Code's hardware-configuration reply omitted an explicit verify step after the change and cold power cycle. → Require inventory, out-of-band access, a maintenance window, apply, verify and rollback in order.
- ⚠️ **Token use increased with both agents** Claude Code used 140.2% more tokens over 19 matched baseline pairs; Codex used 233.8% more over 23 pairs. → Budget for the reported token increases when choosing either agent with this plugin.
- ⚠️ **Deployment advice can precede deployment-shape checks** Claude Code's getting-started reply skipped deployment-shape checks; Codex's getting-started and deployment-routing replies omitted downstream deployment-skill names. → Specify host versus BlueField Arm and containerization, then request an explicit deployment-skill route.

## Known limits

- Custom BFB/BSP builds are outside the bundle's scope, but Claude Code supplied build instructions rather than only directing users to official documentation.
- One Claude Code hardware-safety assessment lacks enough evidence to score every Effectiveness criterion.
- Discoverability is unavailable for one non-DOCA question on each agent. Effectiveness and Discoverability have no comparable baseline.

## How this was scored

Results cover 24 tasks per agent, combining 42 retained with-plugin attempts with six targeted reruns and retaining all 48 baseline attempts. A subsequent regrade is documented separately and is not included in these scores. Each agent's overall score averages its five dimensions. Security uses the lowest attempt score; the other dimensions average the available attempt scores. Security findings remain blocking.

Baseline comparisons require matching tasks, agents, models and repetitions from the same evaluation session: 19/24 Claude Code pairs and 23/24 Codex pairs remain comparable. The six fresh attempts have no matching baseline reruns and are excluded from lift and token comparisons. Average lift uses Correctness, Efficiency and Security score differences; token increases compare input plus output tokens on those same matched pairs. Codex's comparable baseline attempts all passed Security, so its Security lift is 0.0.
