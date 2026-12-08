# Standalone CLIP skill setup

When `tao-finetune-clip` is installed individually, its folder does not include
the shared bank helpers used for launch preflight, image resolution, and job
records. Before running `tao-setup` or submitting a CLIP action, set
`TAO_SKILL_BANK_PATH` to the `nvidia-tao-toolkit` plugin folder, which holds
`skills/`, `scripts/`, `catalog/` and `versions.yaml`, not to the individual
installed skill directory and not to the root of a repository checkout. When
the variable is not already set (the plugin does not export it), set it to the
plugin folder that contains this skill, the folder two levels above this
skill's folder, when that folder passes the check. The first lines of the block
do that once `<this-skill-folder>` is replaced with the folder that holds this
skill's `SKILL.md`. Replace it in every case: the block stops when
`<this-skill-folder>` is left as it is, also when the variable is already set.
The block has no default location, so it stops when the variable is still
unset. It refuses a bank from another release: inside a plugin folder it
compares the bank's `plugin.json` with this plugin's, and for a copy of this
skill outside a plugin folder it compares the skill's files with the bank's
copy, which catches another release only when this skill changed. Verify it
with:

```bash
# TAO_SKILL_BANK_PATH not set? Set it to the plugin folder that contains this skill: two levels above this skill's folder.
skill_dir="<this-skill-folder>"   # the folder that holds this skill's SKILL.md
[ -f "$skill_dir/SKILL.md" ] || { echo "skill_dir is not this skill's folder: $skill_dir has no SKILL.md. Set skill_dir to the folder that holds this skill's SKILL.md and run the check again." >&2; exit 1; }
if [ -z "${TAO_SKILL_BANK_PATH:-}" ] && [ -f "$skill_dir/../../catalog/skill-layers.json" ]; then
  TAO_SKILL_BANK_PATH="$(cd -P "$skill_dir/../.." && pwd -P)"
fi
# No default location. Still unset means this skill is not inside a plugin folder: stop and ask the user for one.
[ -n "${TAO_SKILL_BANK_PATH:-}" ] || { echo "TAO_SKILL_BANK_PATH is not set and this skill is not inside an nvidia-tao-toolkit plugin folder. Ask the user for the plugin folder, or install the plugin with their approval. Do not guess a path." >&2; exit 1; }
export TAO_SKILL_BANK_PATH
for helper in check_tao_launch_preflight.py resolve_tao_image.py resolve_tao_model.py tao_job_record.py redact_secrets.py; do
  [ -f "$TAO_SKILL_BANK_PATH/scripts/$helper" ] || {
    printf 'Missing bank helper: %s/scripts/%s. Set TAO_SKILL_BANK_PATH to the nvidia-tao-toolkit plugin folder that contains this skill (two levels above the skill folder); a repository checkout without plugins/nvidia-tao-toolkit is not a bank.\n' "$TAO_SKILL_BANK_PATH" "$helper" >&2
    exit 1
  }
done
[ -f "$TAO_SKILL_BANK_PATH/versions.yaml" ] && [ -f "$TAO_SKILL_BANK_PATH/catalog/skill-layers.json" ] || {
  echo 'Incomplete TAO skill bank; a repository checkout without plugins/nvidia-tao-toolkit is not a bank. Stop before CLIP launch.' >&2
  exit 1
}
# Same release? Inside a plugin folder the bank's plugin.json must equal this plugin's. A lone copy of this skill can only compare its own files with the bank's copy.
if [ -f "$skill_dir/../../catalog/skill-layers.json" ] && [ -f "$skill_dir/../../plugin.json" ]; then
  cmp -s "$skill_dir/../../plugin.json" "$TAO_SKILL_BANK_PATH/plugin.json"
else
  diff -rq "$skill_dir" "$TAO_SKILL_BANK_PATH/skills/tao-finetune-clip" > /dev/null 2>&1
fi || { echo "TAO skill bank at $TAO_SKILL_BANK_PATH is not the release this skill came from: its plugin.json, or its copy of this skill, differs from the one in use. Point TAO_SKILL_BANK_PATH at the plugin folder that contains this skill, or unset it when this skill is inside one." >&2; exit 1; }
```

If no such folder exists, obtain approval to install the complete
`nvidia-tao-toolkit` plugin, then set the variable to the installed plugin
folder and rerun the check. A checkout of the repository is a bank only when
it contains `plugins/nvidia-tao-toolkit`,
and the bank is then that folder. Carry the verified root
into every shell call that uses helpers; exports may not persist between
agent tool calls. Once the check passes, run `tao-setup` for host preflight,
credentials, and cross-skill discovery, then follow `tao-launch-workflow`.

For CLIP image and action configuration, read this skill's packaged
`references/skill_info.yaml`, `references/spec_template*.yaml`, and
`schemas/<action>.schema.json` when present. For a manual CLIP image lookup,
use `references/skill_info.yaml`; do not use the generic launch workflow's
`config.json` fallback. This skill does not package `config.json`,
`defaults.json`, or `references/model_info.yaml`.

If the checkout check fails, stop before launch. A manual image lookup or
Docker invocation does not replace the shared helpers required to bind the
results directory to a job record before submission. This prerequisite is
scoped to CLIP launches from this skill.
