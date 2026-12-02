<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Mapping Consumer Config To FabricConfig

Translate the consumer's own application, job, or deployment object into a typed
`FabricConfig` in memory. The consumer keeps owning its configuration model;
NVIDIA NeMo Fabric only receives the validated slice it needs.

## Public Config Models

Import these from the top-level `nemo_fabric` package:

| Model | Purpose |
| --- | --- |
| `FabricConfig` | Root config passed to every `Fabric` call. |
| `MetadataConfig` | Agent name and description. |
| `HarnessConfig` | `adapter_id`, `resolution`, and adapter-owned `settings`. |
| `WorkflowConfig` | Registered `target_id` and immutable construction settings. |
| `DiscoveryConfig` | Explicit local descriptor files and directories. |
| `ModelConfig` | Provider, model, credentials (`api_key_env`), endpoint, and sampling. |
| `InstructionsConfig` / `InstructionConfig` | Portable agent instructions with `replace` or `append` composition. |
| `RuntimeConfig` | Input/output labels, artifact location, invocation timeout, and harness turn limit. |
| `EnvironmentConfig` | Execution environment, workspace, and harness-visible variables. |
| `ToolsConfig` / `ToolDefinitionConfig` | Named tool and tool-group definitions plus selection and blocking policy. |
| `McpConfig` / `McpServerConfig` | MCP transport, network URL or stdio executable, separate stdio process arguments and environment, exposure, and optional per-server tool policy. |
| `SkillConfig` | Skill `paths`, or structured `directories`, plus `bundled` skill selection and the `duplicates` policy. |
| `SkillDirectory` / `BundledSkills` | One `skill` or `folder` entry for `SkillConfig.directories`; bundled-skill `enabled`, `include`, or `exclude` selection. |
| `TelemetryConfig` | Telemetry providers. |
| `RelayConfig` and `Relay*Config` | NVIDIA NeMo Relay observability under the top-level `relay` block. |

The [models reference](https://github.com/NVIDIA/NeMo-Fabric/blob/main/docs/reference/api/python-library-reference/nemo_fabric.models.md)
indexes the public config models. The generated pages omit constructor fields and
defaults, so read the installed `nemo_fabric` models (they ship `py.typed`) for
exact field names and defaults.

All bundled adapters except Hermes validate every model role against their
descriptor-owned `model_schema`. Provider identifiers outside the native Claude
and Codex `anthropic` and `openai` paths require both `ModelConfig.base_url` and
`ModelConfig.api_key_env`. Deep Agents keeps dynamic LangChain provider
selection. Undeclared `ModelConfig.settings` fail planning for each of these
adapters. `models.<role>.top_p` and `models.<role>.max_tokens` are normalized
fields. Deep Agents, Hermes, mini-SWE-agent, and Remote Agent declare native
mappings; other adapters fail planning when either field is configured.
Legacy adapter descriptors that instead accept either name through
`extension_schemas.model` receive it in `AgentModelConfig.extensions`. A
descriptor-advertised normalized mapping takes precedence over this compatibility
route.

Omit `instructions.system` to preserve the harness's native system instruction.
When present, `InstructionConfig.mode` defaults to `replace`; set it to
`append` only when the selected adapter descriptor advertises that mode.
Planning rejects unsupported modes before adapter startup.

`RuntimeConfig.response_limits` opts local invocations into SDK response and artifact budgets. Omit it or use `None` to preserve unbudgeted local results; OpenShell retains default transfer budgets when omitted. A limit failure clears output, artifact references, adapter metadata and events while preserving usage, software execution evidence, telemetry references, system stats and resource snapshots.

## Build And Shape

Construct the nested config directly, then adjust capabilities with helper
methods that edit the typed config in place and return it:

- `add_skill_path(path)` / `remove_skill_path(path)` (edit `paths`; `add_skill_path` raises `ValueError` when `directories` is set)
- `add_mcp_server(name, *, transport, url, args, env, authentication, custom_headers, exposure, allowed_tools, blocked_tools, ...)` / `remove_mcp_server(name)`
- `enable_relay(...)` for NVIDIA NeMo Relay observability in the `relay` block
- `ToolsConfig(enabled=..., blocked=...)` for tool policy
- `add_tool_definition(name, kind=..., ref=..., settings=...)` / `remove_tool_definition(name)`
- `block_tools(...)` for additive deny policy

For a stdio MCP server, set `url` to the executable and pass each command-line
argument as a separate `args` element.

Use `add_tool_definition(...)` only when the selected adapter accepts
`tools.definitions` and publishes a `tool_definition_schema`.

The LangChain Deep Agents adapter accepts `kind="python"` tool definitions whose
`ref` is `package.module:attribute`, naming a LangChain `BaseTool` instance
(used as is, no settings) or `BaseTool` subclass (constructed with `settings`)
installed in the adapter environment. The tool's name must equal the definition
key. Custom LangChain `AgentMiddleware` subclasses go in
`harness.settings.deepagents.middleware` as `{"ref": ..., "settings": {...}}`
entries; they run before NeMo Relay, inside tool-policy checks on both sides,
and must implement the async hooks they wrap. Planning checks only the shape; a missing package fails
at runtime start.

`SkillConfig.paths` keeps each adapter's own meaning. For the same meaning on
every adapter, set `SkillConfig.directories` instead, with one
`SkillDirectory(skill=...)` per skill folder or `SkillDirectory(folder=...)`
per folder of skills. Use `directories` only when `paths` is empty.
`directories=[]` loads no external skills. `bundled=None` keeps the harness default for
bundled skills; `BundledSkills(enabled=False)`, `include`, or `exclude` select
them, and `include` and `exclude` cannot be combined. `duplicates` (`reject`,
`first_wins`, or `last_wins`) requires `directories`; `None` keeps the
harness behavior. `directories`, `bundled`, and `duplicates` need an adapter
whose descriptor advertises them, so check with `plan()` or `doctor()`. The
adapter checks the folders when the runtime starts and reports loaded,
skipped, and clashing skills under `output.skills`. Refer to
[Configure Skills](https://github.com/NVIDIA/NeMo-Fabric/blob/main/docs/integrations/harness/skills.mdx).

For controlled Codex runs, set `harness.settings.skill_discovery` to `explicit`
and supply the allowed paths in `skills.paths`. An empty path list requests an
empty inventory. Check the names in `output.skills.loaded`. Explicit discovery
requires an API key via the selected model's `api_key_env`.

Filtered per-server MCP configurations require adapter support for both `mcp`
and `mcp.tool_filters`. An unfiltered server with `allowed_tools=None` and an
empty or omitted `blocked_tools` list requires only `mcp`. `allowed_tools=None`
exposes every discovered tool, while `allowed_tools=[]` exposes none. NeMo Fabric
removes `blocked_tools` after applying the allowlist. Tool names in both lists
must be non-blank, and planning rejects a tool that appears in both lists.
MCP servers requiring authentication additionally require `mcp.auth.oauth2` or
`mcp.auth.service_account`, matching the configured authentication type.

```python
config = FabricConfig(
    metadata=MetadataConfig(name=job.name),
    harness=HarnessConfig(adapter_id=job.adapter_id, resolution="preinstalled"),
    models={
        "default": ModelConfig(
            provider=job.provider,
            model=job.model,
            api_key_env=job.api_key_env,
            base_url=job.base_url,
        )
    },
    instructions=(
        InstructionsConfig(
            system=InstructionConfig(
                content=job.system_instruction,
                mode=job.system_instruction_mode,
            ),
        )
        if job.system_instruction is not None
        else None
    ),
    runtime=RuntimeConfig(
        input_schema="chat",
        output_schema="message",
        timeout_seconds=job.timeout_seconds,
        max_turns=job.max_turns,
    ),
)
config.add_skill_path(job.skill_dir)
```

## Variants Without Files

Create deployment or evaluation variants with deep copies and plain functions.
Each copy resolves, plans, and runs independently.

```python
def with_relay(base: FabricConfig) -> FabricConfig:
    config = base.model_copy(deep=True)
    config.enable_relay(output_dir="./artifacts/relay")
    return config
```

Use this function-and-copy pattern for every variant; keep all variation in
ordinary Python.

For ATOF, use the current configuration and stream sink format in the
[Python SDK guide](https://github.com/NVIDIA/NeMo-Fabric/blob/main/docs/sdk/python.mdx).
Put `RelayAtofFileSinkConfig` and `RelayAtofStreamSinkConfig` instances in
`RelayAtofConfig.sinks`, and set `RelayAtofConfig.enabled=True`.

## Relative Paths

If the config uses relative paths for skills, workspaces, or artifacts, pass
`base_dir=...` to `plan(...)`, `doctor(...)`, `run(...)`, or
`start_runtime(...)`. The base directory anchors those paths to the consumer's
package or job layout, so nothing depends on the process working directory.

## Adapter-Owned And Caller-Owned Data

- Use normalized fields for portable behavior: models, instructions, turn
  limit, runtime, environment, tools, skills, MCP, and telemetry.
- Supply request context through `RunRequest.context` for each invocation;
  request context is not part of `FabricConfig`. To group invocations into one
  NeMo Relay session, set `RunRequest.relay_session_root` to the
  same UUID string on each. Adapters that own an in-process Relay Agent scope
  root propagation at it. An unusable value falls back to per-request sessions
  without an error.
- Use `harness.settings` for adapter-owned configuration declared by the
  selected descriptor. Each bundled adapter declares a closed settings schema.
  Executable paths, state directories, and Relay command discovery are runtime
  implementation details, not adapter settings. Adapter settings are not
  portable. Planning and `doctor(...)` validate them against the schema embedded
  in the exact resolved adapter descriptor; a descriptor without a schema
  accepts only an empty settings map.
- Use `workflow` to select a registered executable target. Set
  `workflow.target_id`; the Adapter Target Descriptor selects the adapter and
  supplies its entry point. `workflow.settings` contains only construction
  settings and is validated against that target's `spec.settings_schema`.
  Do not use workflow settings for caller-owned annotations.
  Omit `harness` for a target-driven run. If both selectors are set,
  `harness.adapter_id` must match the adapter selected by the target.
- Use `metadata` and extension fields outside `workflow` for caller-owned
  annotations NeMo Fabric carries but does not interpret. Config `metadata` is not echoed into
  `RunResult.metadata`: the name surfaces as `RunResult.agent_name`, and for
  caller-owned correlation on a specific invocation set `RunRequest.request_id`,
  which is returned as `RunResult.request_id`.

## Stays Hidden Behind The Boundary

Do not surface these mechanics in the consumer-facing integration:

- Replacing direct SDK calls with a private serialized transport
  (`to_mapping()` is for inspection and private process boundaries; redact
  credentials, headers, metadata, and other sensitive or user-provided fields
  before logging, and never emit an unredacted mapping to logs).
- Importing `nemo_fabric._native` or adapter-internal modules.
- Reimplementing harness start, invoke, or stop logic, or managing adapter
  threads, sessions, or processes.
