# Reports and CI

## JSON fields to read

From `skillevaluator-output-<timestamp>.json` (or `skillevaluator-tier1.json`):

| Field | Meaning |
| --- | --- |
| `overall_passed`, `overall_status` | Command gate: `passed`, `failed`, `incomplete` |
| `publication_status` | `pass`, `neutral`, `fail`, `incomplete`; use for publishing |
| `quality_summary[].overall_score`, `.grade` | Quality 0-100 and A-F |
| `severity_counts` | `critical`, `high`, `medium`, `low` totals |
| `finding_groups[]` | One entry per unique finding (`finding_id` `SEF-...`) |
| `tier3.run_id` | Run identity for the Tier 3 section |

`overall_passed` can be true while an advisory tier did not run; require
`publication_status == "pass"` before claiming a skill is publishable.

`validate` on a skill also writes `BENCHMARK.md`: verdict first, the three
tier states, and `Baseline -> Skill Uplift` columns.

## CI

Guided GitHub setup from a checkout: `skillevaluator ci init` (then
`ci status`). Manual: copy the GitHub or GitLab template from the
repository's `ci/bundles/<version>/` folder.

Recommended keyless gate:

```bash
skillevaluator validate <skills-dir> --profile default --tiers 1 -c \
  -r json,markdown,sarif -o reports --min-score 70
```

Set `--min-score 80` for a stricter gate on every skill. If a downstream job
reads saved JSON, use the [recursive quality gate](https://docs.nvidia.com/skills/skillevaluator/ci-integration#parse-the-json).

Add `junit` to `-r` when the CI system shows native test reports (GitLab
`artifacts:reports:junit`, Jenkins, Azure Pipelines). `tier1` writes
`skillevaluator-tier1.junit.xml`; `validate` on a skills folder writes
`<skill>/skillevaluator-output-<timestamp>.junit.xml` per skill. JUnit
failures follow the same gate as the exit code.

Add `github` to `-r` when a GitHub Actions job runs the CLI itself and needs
inline annotations without uploading SARIF, for example `-r cli,github`.
The format prints to stdout and does not write a file. GitHub shows at most
10 error and 10 warning annotations per step; remaining findings are counted
on the closing notice.

Adopt progressively: run with `|| true` (advisory), then gate on Tier 1,
raise `--min-score`, add `--llm --tiers 1,2` with a masked provider secret,
and finally an advisory Tier 3 job (`--block-on-agent-eval` when ready).
Keep keys in CI secrets exposed through the job environment, never in the
repository. Pin policy with `--policy <policy.yaml>` so severity changes are
reviewed like code.
