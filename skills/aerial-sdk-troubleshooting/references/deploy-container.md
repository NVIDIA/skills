# Deploy and Container Failures

Failures when you start the Aerial SDK (cuBB) containers, and their fixes.
Paths are relative to the repository root.

## run_aerial.sh: quoting the command

**Symptom.** `cuPHY-CP/container/run_aerial.sh` fails with a parse error, or arguments are
split in the wrong place.

**Check.** The launcher joins its remaining arguments into a command string
and runs that string with `/bin/bash -c` inside the container. The host shell
processes quotes and variable expansion before the launcher runs; the
container shell then parses the resulting command string.

For a command whose variables should expand inside the container, pass the
command as one single-quoted host argument. For example:

```bash
./cuPHY-CP/container/run_aerial.sh 'printf "%s\n" "$cuBB_SDK"'
```

This pattern preserves the inner double quotes for the container shell.
It is not a universal quoting rule: a literal apostrophe, a host-expanded
value, or a value containing shell syntax needs its own quoting treatment.
Inspect the launcher's printed command and determine which shell should
expand each variable. `sudo -E` does not change those expansion rules.

**Verify.** The command receives the intended values and argument boundaries.

**Source.** `cuPHY-CP/container/run_aerial.sh` argument handling and `bash -c` behavior.

## Image pull versus image download

`run_aerial.sh` invokes `docker pull` before starting the container.
Unchanged image layers can be reused from the local cache; invoking
`docker pull` does not mean the image is downloaded again in full.

If image layers repeatedly download, check the pull output and available
Docker storage. Detached mode changes the container lifecycle, not image
download behavior; it is not a fix for repeated downloads.
