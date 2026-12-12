# Bug patterns

## Native plugin manifests must participate in validation and signing

Skill Finder intentionally omits root `plugin.json` because that file prevents Codex from loading its native hooks.
The CI request workflow recognized only a root manifest, while the required-status workflow ignored every `plugins/` path.
Together these conditions allowed a green aggregate without executed plugin validation or a package signature.
Recognize root and host-specific manifests at both the PR head and base, watch plugin content in both status classifiers, and retain fail-closed handling for API errors.
Verify an actual signing result on the final candidate; workflow classifier tests alone do not generate or verify a signature.

## Polyglot launchers need complete, recognizable headers

The OSRB scan of Skill Finder 2.0.2 found that the two new Claude command launchers had SPDX declarations but no NVIDIA copyright notices.
The scanner also treated `@rem` SPDX lines and lowercase `rem` copyright lines inconsistently.
Use complete uppercase `REM` header lines inside the Windows heredoc block so Windows and POSIX execution stay intact and the official scanner can classify the file.
Retain separate review findings for policy ambiguity in skill prose; do not add source headers to Markdown or modify the scanner to hide those findings.
