# Hermes Agent: Catalog Lookup and Install

Follow this instead of the `npx` commands in SKILL.md when you are running in
Hermes Agent. Install goes through Hermes so the skill is security scanned and
lands in the active profile, and `npx` stays unnecessary.

`--source nvidia` requires Hermes 0.22 or newer; older versions reject the
flag. If it is rejected, drop `--source nvidia` and filter the results for
`NVIDIA/skills` identifiers yourself.

## Catalog lookup

Use the bundled [catalog search](../scripts/search_catalog.py) with focused product or workflow terms as described in [SKILL.md](../SKILL.md#instructions). Resolve the script from the installed skill directory. Reuse the task's catalog file if you refine the query. On a host without Python, filter the same official metadata locally as described there. Keep discovery separate from installation.

Hermes can block inline interpreter commands such as `python3 -c`. Use the script file directly. Once a candidate fits the task, confirm its exact identifier below.

## Confirm the identifier

Once you have chosen a specific skill, look up that exact name to confirm it is
available in Hermes and to get its identifier:

```bash
hermes skills search <skill-name> --source nvidia --json --limit 100
```

An exact skill name is a narrow query, so this stays small. Pass `--limit 100`
anyway; the default is 25, which silently truncates broader matches.

## Install

Use the `Identifier` from that result, copied verbatim:

```bash
hermes skills install <identifier>
```

Casing determines trust, not the number of path segments. `NVIDIA/...` resolves
to the trusted first-party source; `nvidia/...` resolves to a community-trust
mirror with a placeholder description. Always use `NVIDIA`.

The identifier may be a longer path such as `NVIDIA/skills/skills/<skill-name>`;
that form and the short `NVIDIA/skills/<skill-name>` both resolve to the same
trusted skill with the same scan hash.

Confirm an identifier you are unsure about before installing it:

```bash
hermes skills inspect <identifier>
```

Hermes prompts for confirmation itself, so do not pass `--yes` on the user's
behalf.
