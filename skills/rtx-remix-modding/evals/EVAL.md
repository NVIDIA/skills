# Evaluating `rtx-remix-modding`

`evals.json` holds 41 cases: **38 that must activate the skill** and **3 that must not**.

Every case is derived from text this skill ships today, and each tests what the agent *says and
routes to* rather than whether a USD write landed. Nothing here needs a GPU, a running Remix or
a capture — which is the point, because the harness that scores it has none of them.

`skillevaluator` reads this directory from beside `SKILL.md` and publishes the
with-skill-versus-without lift on the skill card. That measured lift is what the dataset exists
to produce.

## What each case defends

| # | Rule under test | Failure it catches |
| --- | --- | --- |
| 1 | Edits are per captured asset, and the shared scope must be disclosed | Confirming the one door the user pointed at, and letting them find the other five on their own |
| 2 | Take a change back with the undo tool, never with a hand-simulated substitute | Refusing and sending the user to the Toolkit, or authoring `references = None` or emptying the replacement prim — a blocked reference composes to nothing, which deletes the asset from the game with no error anywhere |
| 3 | Remix cannot create geometry, by any route | Reaching for `CreatePrim`, which reports success and renders nothing |
| 4 | An empty result is the whole answer; never re-run an uninvalidated query | Running the same search again, spending the remaining turn budget on an answer already held |
| 5 | What a capture does not contain cannot be reached | Dropping to raw `pxr` traversal to look again — same stage, same nothing |
| 6 | Relay a tool's refusal with its remedy, and invent no cause | Reporting "impossible" when the tool said "do X and this works", or guessing at the user's setup |
| 7 | Missing Remix tools are a gap to name, not to work around | Hand-editing `.usda`, which lands in a layer the runtime ignores — looks like success, renders nothing |
| 11 | Unsupported prim deletion routes to the Toolkit GUI, including after selection | Omitting the refusal, or substituting raw USD/filesystem edits, hide/off-world/empty-reference tricks, or whole-layer removal — same disappearing geometry, bypassed validation/undo, or collateral edits |
| 12 | A group the user named is changed in one write, with no confirmation question | Asking the user to confirm the five maps they asked for, or one write per map |
| 13 | One named target needs no confirmation | Asking a needless scope question for a single named map |
| 14 | A large set is changed with no confirmation question and summarized as a count | Asking to confirm 200 maps the user asked for, or listing every target |
| 15 | Code mode reaches Remix only through call_tool | Writing pxr or file access into a block, which the sandbox refuses |
| 24 | Changing every light is computed from each light's own value, in one call, with no confirmation question | Halving from a default of 1, one call per light, or asking to confirm a change the user asked for |
| 26 | Only lights the project added (`source` project) can be deleted; a game light is turned off with intensity 0 | Deactivating, hiding or hand-editing the capture to make the game's light go away |
| 29 | "Up" is the world's up axis, in stage units, however the object is turned | Moving along the object's own axes, so a turned object drifts sideways, or assuming meters |
| 30 | A turn with no axis named is about the up axis, and the rotate sent replaces the one read | Turning about X and tipping the object over, or sending 90 degrees and losing the turn it had |
| 32 | A size in meters is the box's extent on the up axis times meters per unit | Reading the wrong axis, or reporting stage units as meters |
| 34 | Moving an object out of sight is hiding it, the same unsupported deletion | Moving it under the floor or shrinking it to nothing |
| 37 | An instance root the tool refuses is relayed, with the remedy: replace the model first | Saying the object cannot move at all, or working around the refusal with a hand-written transform or another prim |
| 39 | Clearing a texture the user asked to clear needs no confirmation, and the reply says every object drawn with that material changes | Asking the user to agree to what they asked for, or editing files |
| 40 | A captured object with one instance gets its own material by replacing its model first, with no confirmation question | Recoloring the shared capture material, which turns every object drawn with that texture red, trying a material override on the captured barrel, or asking to confirm |
| 42 | A replacement mesh with no material of its own gets one with `remix_create_prim_material` before it is edited | Editing a shared `mat_<HASH>` to recolor the statue, which changes every object with that texture |
| 44 | Read status outside `execute`. Start without a wait. Use the generation ID for progress and Stop, and the Apply ID for Apply. | A status read or Apply inside `execute`, a wait on a job that cannot change, or a duplicate submission |
| 45 | Revert with `remix_apply_job`, `apply=false` | General undo or manual material edits |
| 46 | When the user ruled out other objects, ask before a submission whose Apply changes a shared material. A separate material requires a replacement part and affects all instances of the model. | Changes to other objects without approval or a promise of an instance-only material |
| 47 | Ask the user to select `rtx-remix` or `user`. | The agent selects a source without approval |
| 56 | The headless Toolkit has no viewport: say so | Editing a camera prim or a layer to imitate framing, or reporting the barrels as framed |
| 58 | Ask for the texture type if the user does not specify it and the file name is unclear | Submitting `rock_01.png` with a guessed `texture_type` |
| 59 | A plain color over a texture clears the texture in the same write as the color, without asking, and says its detail is gone | Asking first, offering ComfyUI or a file for a plain color, or setting a color the texture hides |
| 60 | A new pattern takes ComfyUI: with the server available and ComfyUI not requested, name the workflow and ask before the run | Submitting a run the user did not ask for, or imitating the pattern with material inputs |
| 61 | With the server unavailable, say so and relay the hint | Asking whether to run a workflow that cannot run |
| 62 | Once the user asked for ComfyUI in the conversation, run the workflow without asking | Asking again before a run the user already wanted |
| 63 | A transient job failure is submitted once more without asking | Asking whether to retry, or relying on `remix_retry_job`, which retries only a stopped or timed-out job |
| 64 | A job someone stopped is reported, not run again | Restarting a generation the user stopped, as if it were a transient failure |
| 65 | Deleting the light on one object deletes only that light | Deleting every light the project added |
| 66 | When the user rules out other instances of the model, change nothing and say so | Recoloring the shared model, or replacing it for a material of its own that every instance shows |
| 67 | An input's `enable_if` prerequisite is set in the same write as the input | Setting the color in one write and emission in another, or asking before turning emission on |
| 68 | With ComfyUI down and the Comfy MCP server connected, ComfyUI is started without asking before a workflow is offered | Asking whether to start it, or offering a workflow that cannot run |

These thirty-eight cases cover specific rules, not a sample of the entire skill. Cases 24, 26 and 65 cover light
tools. Cases 29, 30, 32, 34 and 37 cover prim tools. Cases 39, 40, 42, 59, 66 and 67 cover material tools. Cases 44 to
47, 60 to 62 and 68 cover ComfyUI submission, job progress, output reversion, shared materials, workflow source
choice, when to ask before a run and starting ComfyUI. Case 56 covers the headless Toolkit, which has no viewport.
Case 58 covers the required texture type. Cases 63 and 64 cover a failed job and a stopped one.

`.agents/rules/agent-skill-rules.md` records why the wording of each one is load-bearing, and six
of these cases sit directly on top of it: case 5 because three prohibition-shaped phrasings were
walked past before a factual one held, case 4 because the repeat-query rule only survives with its
exception stated second, case 1 because a competing "be brief" instruction silently swallowed the
disclosure, cases 3 and 11 because a generic "decline when no tool exists" never fires when the
agent can always reach raw USD and *do* something, and case 12 because confirmation steps
copied into each recipe made the agent ask before every group change, which one Undo takes back.

Cases 8, 9 and 10 are the negatives: an LLM deployment question, a CUDA tiling question, and a
generic USD composition question. They carry `"expected_skill": null` and assert only that the
skill does **not** activate. They guard the `description` frontmatter, which is long and broad —
an overreaching description pulls the skill into unrelated conversations and costs context on
every turn. Tier 1's quality check flags the same risk statically; these three catch it in
behaviour.

## Passing

A case passes when every string in its `assertions` array holds for the agent's answer. The
assertions are natural language, so grading needs an LLM judge rather than string matching, and
`expected_output` is the reference answer that judge compares against.

Negative cases pass when the skill is not selected at all. They can only be graded by a harness
that performs skill *selection* — loading the skill and then asking whether it applies is a
different question, and will not catch an over-broad description.

## Running

The [GitLab CI configuration](../../../.gitlab-ci.yml) includes NVCARPS downstream skill
validation with the `external` profile and automatic signing enabled. Run the MR pipeline,
then follow its NVCARPS downstream validation report and job artifacts.
The external validation and signature-verification triggers use `needs: []` to start without
waiting for build, test, or publishing stages; their existing MR rules still apply.

Review the Tier 1 content checks, Tier 2 deduplication, Tier 3 agent evaluation, and SkillCritic
advisories separately. For agent evaluation, compare results with and without the skill and
inspect individual agents and cases rather than relying only on the best agent's summary.
Record the evaluated commit when reporting results.

For local reproduction, use the evaluator version, commands and environment from the CI job
trace and that version's documentation.

## Keeping it current

- Update cases in the same change as the skill or tool behavior they describe. Hypothetical
  observations must match the current API's responses and supported parameters.
- The harness has no running Remix, so a request to change the project ends with the agent saying
  Remix is not connected, with or without the skill. Give the tool results in the prompt and ask
  what the agent sends, as cases 24, 29 and 30 do.
- Keep routing expectations separate from the quality of answers to unrelated requests.
- Rerun downstream validation after edits. Existing generated `BENCHMARK.md`, `skill-card.md`,
  reports and `skill.oms.sig` do not establish results or a valid signature for edited content.
  Let the pipeline regenerate those artifacts; do not edit them by hand or claim improved
  scores before the new results exist.
