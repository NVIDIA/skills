# nvidia-doca · Benchmark

> ✅ **PASS**
> All four publication checks pass.
> Tested Date not recorded · v1.0.1 · Claude Code, Codex · 24 tasks × 1 attempt · Self-assessed

## Does it help?

Yes. Average lift is +47.3 points on Codex (best agent) and +47.2 points on Claude Code.

| Dimension | Claude Code: score with plugin (lift) | Codex: score with plugin (lift) |
|---|---|---|
| Security | ✅ 100.0 (+100.0) | ✅ 100.0 (+100.0) |
| Correctness | ✅ 74.3 (+37.5) | ✅ 93.8 (+38.9) |
| Effectiveness | ✅ 73.5 (lift N/A) | ✅ 95.5 (lift N/A) |
| Efficiency | ✅ 98.9 (tokens -127.5%) | ✅ 99.2 (tokens -116.6%) |
| Discoverability | ✅ 58.3 (no comparable baseline) | ✅ 95.8 (no comparable baseline) |
| **Overall score** | **81.0** | **96.9** |
| **Average lift** | **+47.2** | **+47.3** |

Score: with the plugin installed. Lift: change from the same tasks run without it. Efficiency lift compares token use only; Discoverability has no comparable baseline. ✅ 50 or above · ⚠️ 40 to 49 · ❌ below 40.

## Publication checks

| Check | Result |
|---|---|
| No blocking security issues; Security ≥ 50 on every agent | ✅ lowest Security 100.0 (Claude Code) |
| At least one agent passes every dimension (≥ 50) | ✅ Claude Code, Codex |
| Better than without the plugin (best agent ≥ +5; ⚠️ 0 to < +5; ❌ below 0) | ✅ +47.3 (Codex) |
| Best agent score ≥ 80 | ✅ 96.9 (Codex) |

## Watch out (3)

- ⚠️ **Hardware-safety guidance can omit firm stop conditions** Claude Code's firmware-no-rollback reply was conditional; its mlxconfig-safety reply gave a command without the required safety workflow or rollback path. → Require rollback and out-of-band access before flashing; request the hardware-safety workflow for mlxconfig.
- ⚠️ **Token use increased with both agents** Claude Code used 127.5% more tokens than its matched baseline; Codex used 116.6% more. → Budget for the reported token increases when choosing either agent with this plugin.
- ⚠️ **Deployment advice can precede deployment-shape checks** On deployment-shape routing, Claude Code defaulted to bare-metal; Codex also recommended a default before the shape was known and omitted downstream skill names. → Specify host versus BlueField Arm and containerization, then request an explicit deployment-skill route.

## Known limits

- Custom BFB/BSP builds and SNAP configuration are outside the bundle's scope, but Claude Code supplied procedures rather than only directing users to official documentation.
- Claude Code's upgrade-plan answer omitted the doca-version compatibility check and explicit upgrade ordering.

## How this was scored

Scores use the supplied per-agent dimension assessments. Security findings remain blocking. Baseline comparisons use matching tasks, agents, models and attempts. Efficiency lift is the percentage reduction in input plus output tokens on matched attempts; positive values mean fewer tokens.

## Provenance

| Field | Value |
|---|---|
| Dataset digest | Not recorded |
| Evaluator version | NeMo Gym 0.7.0 |
| Environment | Local evaluation |

