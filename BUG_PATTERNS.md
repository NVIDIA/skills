# Bug patterns

## Native plugin manifests must participate in validation and signing

Skill Finder intentionally omits root `plugin.json` because that file prevents Codex from loading its native hooks.
The CI request workflow recognized only a root manifest, while the required-status workflow ignored every `plugins/` path.
Together these conditions allowed a green aggregate without executed plugin validation or a package signature.
Recognize root and host-specific manifests at both the PR head and base, watch plugin content in both status classifiers, and retain fail-closed handling for API errors.
Verify an actual signing result on the final candidate; workflow classifier tests alone do not generate or verify a signature.
