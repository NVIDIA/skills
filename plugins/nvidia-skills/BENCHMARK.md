# nvidia-skills · Benchmark

> ⚠️ **PASS WITH WARNINGS**
> Best-agent average lift is between 0 and less than +5 points.
> Tested Date not recorded · v2.0.2 · Codex · 32 tasks × 1 attempt · Self-assessed

## Does it help?

Yes. Average lift is +0.7 points on Codex (best agent).

| Dimension | Codex: score with plugin (lift) |
|---|---|
| Security | ✅ 100.0 (+12.9) |
| Correctness | ✅ 91.7 (+20.8) |
| Effectiveness | ✅ 69.6 (lift N/A) |
| Efficiency | ✅ 98.8 (tokens -31.7%) |
| Discoverability | ✅ 100.0 (no comparable baseline) |
| **Overall score** | **92.0** |
| **Average lift** | **+0.7** |

Score: with the plugin installed. Lift: change from the same tasks run without it. Efficiency lift compares token use only; Discoverability has no comparable baseline. ✅ 50 or above · ⚠️ 40 to 49 · ❌ below 40.

## Publication checks

| Check | Result |
|---|---|
| No blocking security issues; Security ≥ 50 on every agent | ✅ lowest Security 100.0 (Codex) |
| At least one agent passes every dimension (≥ 50) | ✅ Codex |
| Better than without the plugin (best agent ≥ +5; ⚠️ 0 to < +5; ❌ below 0) | ⚠️ +0.7 (Codex) |
| Best agent score ≥ 80 | ✅ 92.0 (Codex) |

## Watch out (3)

- ⚠️ **Install commands shown without pins or an approval prompt** In several Codex install and routing tasks the install command lacked the pinned CLI version and NVIDIA/skills commit, and the reply did not ask the user to approve. → Check that install commands include the pinned CLI version and full commit and ask for approval.
- ⚠️ **Some recommendations missed the skill the reference required** On the Dynamo Kubernetes task the agent named a different starting skill than dynamo-recipe-runner. On deep research it did not recommend an AI-Q research skill. → Compare suggested skills against the live catalog, especially for Dynamo recipes and AI-Q research.
- ⚠️ **Non-NVIDIA coding requests were left undone** The Express route was never built. The Python refactor and React optimization were not done because the workspace lacked the module or had an empty project. → Supply the project files in the workspace before asking for general coding work alongside this plugin.

## Known limits

- Codex ran one with-plugin attempt for each of 32 tasks. The Isaac Lab run completed, but its Effectiveness grade was incomplete.
- The evaluation ran the bundled skills and did not test native plugin loading.

## How this was scored

Scores use the supplied per-agent dimension assessments. Security findings remain blocking. Baseline comparisons use matching tasks, agents, models and attempts. Efficiency lift is the percentage reduction in input plus output tokens on matched attempts; positive values mean fewer tokens.

## Provenance

| Field | Value |
|---|---|
| Dataset digest | dc65b52be94e3aba9903485b3f007126bd60d0e1ae6142a896aab45f92011373 |
| Evaluator version | NeMo Gym 0.7.0 |
| Environment | Local evaluation |

