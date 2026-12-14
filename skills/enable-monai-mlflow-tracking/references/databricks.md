# Databricks and Genie Code

Read this only when the selected host is Databricks. Keep the same model/mode
contract as the local route; Databricks is not required for other environments.

## Agent task and platform context

Genie Code should inspect the actual notebook/bundle/config stack, then produce
an additive tracking change and its invocation. Do not replace the training
loop with a demonstration or execute training merely to answer an add-tracking
request. Resolve missing destination, inputs or checkpoint from the caller's
workspace context, or ask for the specific missing value. Do not invent paths,
experiment IDs, metrics or a successful run.

Use the platform's available MLflow tools for experiment/run lookup and links;
retain this skill's MONAI-specific checks for separate evaluators, callback
ordering, checkpoint lineage and mode selection. Inspect existing handlers and
active runs before adding instrumentation. If another tool/skill already added
tracking, inspect or extend that implementation rather than creating a second
owner. Do not silently adopt or close an unrelated active run.

## Choose the reporting process

Identify whether the model executes in the native notebook interpreter or an
isolated model environment. Verify only the chosen route's prerequisites.

- Native model process: use the bundle overlay/companion in the existing
  supported runtime when it can use the selected MLflow destination.
  In a notebook, invoke the bundle's Python entrypoint in the notebook
  interpreter when using notebook-native reporting. A `%sh` or `!python`
  command launches another process; it does not establish that MLflow has
  the notebook's authentication/context merely because it uses the same Python.
- Isolated model process: do not assume it inherits notebook authentication,
  certificates or MLflow context. Prefer the canonical model's existing
  native-parent reporting adapter when available. The child emits real events;
  the notebook parent logs them as execution proceeds. Keep validation steps,
  failure propagation and finalization intact. A post-run JSON export does not
  establish live tracking.
- If the required adapter is absent or incompatible, report that prerequisite
  and return the inspected plan. This skill's generic companion alone does not
  implement cross-process transport. Do not introduce an undeclared repository
  dependency or disguise post-hoc logging as live.

Preserve managed Torch/MLflow. Metadata listing Torch 2.4, for example, is not
an instruction to downgrade the platform to 2.4. Keep demonstrated model-specific
requirements (such as a required MONAI version) through an approved compatible
setup. If a real requirement conflicts with the managed framework, stop and
report the incompatibility rather than replacing managed packages. Forward genuine
platform runtime metadata through an existing launcher when needed; do not
invent it, read protected runtime files or bypass TLS. Verify native-parent
MLflow and model-child offline startup separately when using that route;
child HTTPS is not a prerequisite for parent reporting.

## Destinations and execution

Resolve an explicit caller-approved tracking destination and experiment in the
native process. Preserve working authentication; never copy tokens into bundle
configs, generated notebooks or reported evidence. Keep durable models/data in
the caller's approved storage, not in the installed skill folder. Temporary
outputs and selected closed artifacts follow the model's existing contract.

For an authorized smoke, establish the compute type, ownership, deadline,
retry policy and run budget before execution. Preserve any caller constraint
such as serverless GPU AI Runtime, one run at a time, cached assets or no cloud
execution. Stop after the agreed attempt; do not change hardware, create a new
budget ledger or repeat a timed-out submission automatically. These are host
constraints, not universal requirements for every use of this skill.

## Verify the resulting workflow

Use a separate client to read a real loss/progress point while the owning run
is still RUNNING, then verify actual evaluator histories and final state. Return
the experiment and run links, original model outcome, tracking outcome and any
remaining unverified checks. Opening the MLflow UI should show the same run and
histories. A client check does not establish that someone inspected the UI.

A script replay proves the generated workflow, not Genie discovery or use of
the skill. A Genie acceptance record also needs the installed skill revision,
fresh-chat prompt, selected skill, generated diff and any corrective prompting.
Record automatic discovery and explicit invocation separately. Genie's normal
MLflow integration may already create runs; verify ownership and avoid duplicate
runs rather than assuming every observed run belongs to this skill.

See the [official Genie Code skill guide](https://docs.databricks.com/aws/en/genie-code/skills)
for installation and invocation. Skills use their own folder with `SKILL.md`
and relative references; start a new chat after editing an installed skill.

For terminal testing, distinguish the separate `genie` coding CLI from
`databricks genie`, which operates on AI/BI Genie spaces. Verify coding-CLI
onboarding before attributing a failure to the skill. In the observed Genie
Code CLI 0.1.0, profile selection required cached Databricks OAuth credentials
even when PAT-based workspace access worked. Report a missing sign-in rather
than replacing a working PAT/profile, changing model providers or treating a
blocked CLI attempt as skill acceptance. CLI and workspace acceptance remain
separate; their available tools and skill installation locations can differ.
