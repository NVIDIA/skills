# Setup checkpoint contract

Use one JSON object with these required fields. `null` means unknown or unavailable, never verified.
Empty arrays mean no recorded items. Record evidence locations or sanitized excerpts, not secrets.

| Field | JSON type and meaning |
|---|---|
| `schema_version` | Integer `1` |
| `skill_name` | String `ai4m-afx-sdk-setup` |
| `skill_version` | String matching the skill's metadata version |
| `target` | Object with `os`, `architecture`, `gpu`, `driver`: each string or `null` |
| `components` | Array of component objects defined below |
| `completed_stages` | Array of strings naming stages actually completed |
| `blocked_stage` | String naming the blocked stage, or `null` |
| `checks` | Array of objects with `name` (string), `status` (`passed`, `failed` or `unperformed`), and `evidence` (array of strings) |
| `next_action` | String describing the next supported action or missing evidence |

Each component object has `kind` (`core`, `feature`, `model` or `sample`), `name` (string),
`version` (string or `null`), `path` (string or `null`), `sha256` (64 hexadecimal characters or
`null`) and `evidence` (array of strings). For a directory, `sha256` stays `null`; identify relevant
version files, binaries, models or supplied manifests as separate component records when checks
depend on their bytes. Keep the official compatibility/sample-revision citation in `evidence`.

On resume, validate these fields, schema and skill identity first. If missing, unreadable or
incompatible, retain the old record and inspect current evidence without reusing its checks.
Compare the target, versions, paths and relevant file digests before reusing any completed stage.
A changed or uncheckable dependency invalidates only checks that rely on it. Never infer success
from a checkpoint, fill unknown identities by guessing, or automatically retry a failed stage.
