# Support report template (unresolved problems)

Use this when the failure is still not fixed after diagnosis, or the cause is unknown. Fill it from evidence already
collected; mark anything not collected as "not collected" rather than guessing. Show it to the user, ask before
saving it to a file (in their workspace, never in this skill's folder), and never post it anywhere for them.

## Sanitization rules — the report must never contain

- API keys, tokens, passwords or credentials of any kind: NGC keys (they start with the `nvapi` prefix), any long
  random-looking string, `Bearer …`, `token=`, `key=`, `password=`.
- User names, real names, email addresses.
- Home or profile folders: replace with `<HOME>`. Replace the SDK folder with `<ARSDK_ROOT>`, the samples checkout
  with `<SAMPLES>`, the build folder with `<BUILD>`, and any other private folder with `<PATH>`.
- Host names, computer names, domain names, IP or MAC addresses: replace with `<HOST>`.
- GPU UUIDs and serial numbers (`nvidia-smi -q` prints them; use the name, driver and compute capability only).
- Internal URLs, private repository addresses, license files, or the content of the user's media.

### Sanitization check (run before showing the report)

1. Look up, without printing them into the report, the local user name and computer name (`whoami`, `hostname`;
   PowerShell `$env:USERNAME`, `$env:COMPUTERNAME`) and the home folder path.
2. Search the draft for each of those values (case-insensitive) and for these patterns: the `nvapi` key prefix,
   `Bearer `, `token`, `key=`, `password`, `@` followed by a domain, any path under the system's user-profile or
   home folders (Windows `Users` folder on the system drive, Linux `home`, macOS `Users`), `GPU-` followed by a UUID,
   and IPv4 addresses (`\b\d{1,3}(\.\d{1,3}){3}\b`).
3. Replace every hit with the placeholder above, except a labelled version number (if unsure, replace it). Re-run the
   search until only those remain.
4. Output tails and logs are the most common leak. Sanitize them line by line; trim to the relevant part.

## Template

```markdown
# NVIDIA Augmented Reality (AR) SDK — support report

## Summary
<One sentence: what fails, at which stage, and the exact error line.>

## Outcome
Not fixed. <Or: cause unknown / workaround only — say which.>

## Environment
- OS, version and CPU architecture: <e.g. Windows 11 23H2 x64 / Ubuntu 22.04 x86_64 / Windows 11 on Arm>
- GPU: <name>, compute capability <x.y>; NVIDIA driver: <version>
- AR SDK Core: v<version from arsdk_version.h>
- Features installed (name and v<version>): <list from <ARSDK_ROOT>/features/*/include/*.h>
- Samples: <release tag or commit> <or "own application">
- Build tools: CMake <ver>; <Visual Studio version / compiler and version>
- Deployment: <native | WSL | container>; Triton server release: <ver or n/a>

## Stage
<download/install | configure/build | start-up | feature create/load | processing | output | Triton | container | performance | own code>

## Steps to reproduce
1. <Working directory, relative or with placeholders>
2. <Exact command, sanitized>
3. <Input description: format, resolution, frame rate, length — not the content>

## Expected vs actual
- Expected: <…>
- Actual: <…>
- Exit code and shell: <value, as printed by which shell>

## Output tail and logs (sanitized)
<last 30–50 relevant lines including `[E]` and `Error:` lines; verbose SDK log or CMake output, or "not collected">

## What was tried
| # | Change | Result |
|---|---|---|
| 1 | <…> | <still fails: same error / new error: …> |

## Observed vs suspected
- Observed: <facts only>
- Suspected (not confirmed): <cause and why>

## Anything left changed or running
<settings changed and how to undo them; processes or containers still running; or "none">
```

## Where to get help (public channels only)

Suggest the channel that fits; the user decides and posts it themselves.

- **NVIDIA Developer Forums** — [forums.developer.nvidia.com](https://forums.developer.nvidia.com) (search for
  existing threads first; post in the AI for Media area, which covers the AR SDK).
- **NVIDIA Enterprise Support** — for organizations with an NVIDIA support contract; open a case through their
  support portal.
