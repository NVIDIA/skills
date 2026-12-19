# Troubleshooting handoff contract

Use one JSON object with these required fields. `null` means unknown or unavailable. Keep sensitive
values out of commands, excerpts and identities; a redacted/unknown value cannot establish reuse.

| Field | JSON type and meaning |
|---|---|
| `schema_version` | Integer `1` |
| `skill_name` | String `ai4m-afx-sdk-troubleshoot` |
| `skill_version` | String matching the skill's metadata version |
| `environment_identities` | Object with `os`, `architecture`, `gpu`, `driver`, `target` (each string or `null`) and `effective_options` (object of sanitized string values) |
| `component_identities` | Array of identity objects defined below |
| `failure_evidence` | Array of objects with `stage`, `call`, `status`, `command`, `working_folder`, `log_path`, `excerpt` (each string or `null`) |
| `correction_state` | Object with `status` (`none`, `planned`, `partial`, `applied` or `restored`) and `files` (array of file-state objects defined below) |
| `dependency_status` | Array of objects with `subset` (string), `required_evidence` (array of strings), `satisfied` (boolean); unknown prerequisites are unsatisfied |
| `recheck_outcomes` | Array of objects with `name` (string), `status` (`passed`, `failed` or `unperformed`), `evidence` (array of strings) |
| `next_action` | String naming the next check, missing evidence or authorized action |

An identity object has `role` (string, such as config/model/binary/input/package-version), `path`
(string or `null`), `sha256` (64 hexadecimal characters or `null`), `version` (string or `null`)
and `observations` (array of strings naming the checks that depend on it). Record hashes of files,
not directory names. An unavailable digest stays `null` and cannot support reuse of a byte-dependent
observation.

A file-state object has `path` (string), `original_path` (preserved-copy path or `null`),
`before` and `after` (each an identity state). An identity state contains `exists` (boolean or
`null`) and `sha256` (64 hexadecimal characters or `null`). Record absence explicitly; `null`
means it could not be checked. Preserve the original before each planned edit and the state
actually left by a partial repair. Never invent a digest or treat a failed write as unchanged.

On resume, validate field types, `schema_version`, `skill_name` and `skill_version`. Unknown or
incomplete contracts start at Ask with current evidence; retain the old handoff without reusing
its observations. For a compatible handoff, compare each current dependency with its recorded
identity. Changed or uncheckable identities invalidate their dependent observations. Restoration
also needs authorization and an exact current match to the recorded post-repair state. Before
copying a preserved original, verify its SHA-256 against the recorded `before.sha256`; a missing,
unreadable or mismatched copy blocks restoration and leaves the target untouched. If `before.exists`
is `false`, authorized restoration may remove only the recorded newly created file after its current
hash matches `after.sha256`; an already-absent target needs no action. Never infer removal permission
from a checkpoint. A target mismatch must not overwrite later work. For blocked or failed
restoration, retain the actual file states, put the reason in `failure_evidence` and the manual
recovery next step in `next_action`, then Report without another restoration attempt. Continue to
Report on a failed correction/recheck, not another loop.
