---
license: Apache-2.0
name: doca-container-deployment
description: >
  Running an in-bundle DOCA service as a container on a BlueField (Argus,
  DMS, Firefly, or UROM service): kubelet standalone watching a static-pod
  manifests directory, YAML pod-spec drop, kubelet status / ENTRYPOINT
  logs / per-service liveness. Trigger on "how do I run my built service
  on the BlueField?", "where do I drop the pod-spec YAML?", "pod stuck in
  Pending / ImagePullBackOff / CrashLoopBackOff", "container Running but
  service isn't ready", "pod restart-loops after edit", or "DMS and
  Firefly together", even without naming container deployment. A
  DOCA-linked binary launched directly on the host or Arm belongs to
  doca-bare-metal-deployment. Covers smoke-before-bulk and the layered
  error taxonomy (pod-spec, scheduling, image pull, runtime, mount,
  network, version, host). Refuse and route elsewhere for per-service
  config schemas, DOCA install, library-API questions, external NVIDIA
  services (BlueMan, HBN, SNAP, Virtio-net), or full Kubernetes-cluster
  ops.
metadata:
  author: NVIDIA <doca-feedback@nvidia.com>
  kind: library
  doca_version: "3.6"
  tags: "doca, container, deployment"
compatibility: >
  No DOCA install required to read this skill (it is an overlay loaded
  against any DOCA artifact skill); the validation steps within DO
  require a live DOCA install at /opt/mellanox/doca.
---

# DOCA container deployment

> **Host checks.** Commands here that inspect the user's DOCA host (listing or reading `/opt/mellanox/doca`, release files such as `/etc/mlnx-release` or `/etc/nvidia/bf-release`, `/dev/mst`) or reach the BlueField (RShim, SSH, BMC) are for that host. Run them yourself only if the user confirms you are on it; otherwise answer from this skill, give the commands for the user to run, and treat values you can't see as unknown.

## Examples

- **"How do I run a DOCA service container on BlueField?"** —
  this is in scope after the setup recognize front door. Drop
  a documented pod spec; do not invent YAML or image tags.
- **"The pod spec is in the directory but the pod never
  starts."** — walk the eight-layer taxonomy before letting
  kubelet restart-loop the pod.

## Instructions

Follow Loading order below. Open the tasks companion for
configure / run / debug. Open the capabilities companion for
the kubelet-standalone contract. Open both when a workflow step
depends on a contract rule; otherwise open only the one the
question needs. Steps that depend on the kubelet-standalone contract
(open the capabilities companion too): `## debug` layer 4
(restart-loop stop mechanics in `## Safety policy`), `## run` step 3
(kubelet status surface), `## test` step 2 (destructive-smoke
reconcile semantics), and `## modify` step 6 (staging outside the
watched directory). All other steps need only the tasks companion.

**Where to start:** This skill is for *operating* the cross-cutting
DOCA container-deployment runtime — the shared pattern every DOCA
service on the BlueField uses to come up (kubelet standalone agent
on the BlueField Arm watching a static-pod manifests directory; the
operator drops a YAML pod spec into that directory; kubelet schedules
the pod and runs the container).

**If the developer has NOT yet decided container vs. bare-metal**
(*"I just got a BlueField, what now?"*, *"my code is built, how do I
run it?"*, *"how do I deploy this?"*), route them BACK to
`doca-setup/SKILL.md` first.
That is the front-door routing decision. The wrong failure mode is
to silently push every developer onto the container path because the
agent loaded this skill first. `## recognize` detects the system
shape, asks the minimum residual question, and lands the developer on
either this skill (when the workload is a packaged DOCA service to
drop on a BlueField) or the bare-metal-path sibling
`doca-bare-metal-deployment/SKILL.md`
(when the workload is a DOCA-linked application binary the developer
launches directly).

**If the developer is already on the container path**, open
the tasks companion and start at
`## configure`. If the question is *what shape
of runtime is this and what does the deployment contract look like*,
start at the capabilities companion. For per-service
overlays, follow the per-service skill under `skills/services/` that
layers on top of this one — the supported overlays are Argus, DMS,
Firefly, and UROM service. Flow-Inspector and OS-Inspector are
outside this bundle's scope; route them through
`doca-public-knowledge-map/SKILL.md`
instead of applying this runtime overlay. Externally-productized
NVIDIA services (BlueMan, HBN, SNAP, Virtio-net, DOCA Telemetry
Service as productized, …) are also out of scope and route through
that map. If DOCA is
not installed on the BlueField target yet, route to
`doca-setup/SKILL.md` first.

## Audience

This skill serves **external operators and platform teams who deploy
DOCA service containers on BlueField** — i.e., people who have a
BlueField with DOCA installed on the Arm side, a container runtime
plus the kubelet standalone agent already present per the BlueField
OS image, and the host-OS permissions the public DOCA Container
Deployment Guide names for the chosen service. The skill is the
shared deployment runtime; each per-service skill in the bundle
(see the list in [`## Related skills`](#related-skills)) supplies
the service-specific config schema, paired-workload contract, and
"healthy" definition.

It is **not** for NVIDIA developers contributing to the BlueField
container runtime or to kubelet itself, and it is **not** a generic
Kubernetes tutorial. Kubelet runs on the BlueField in *standalone*
mode here — no full Kubernetes control plane, no `kubectl` against
a cluster API server — and the substantive answer to most
container-deployment questions on the BlueField is the public DOCA
Container Deployment Guide. This skill teaches the agent which
guide to quote, in what order to walk it, and how to map a symptom
to a layer; it does NOT re-invent kubelet flags, pod-spec field
names, or static-pod path strings. The shared deployment runtime
described here is the cross-cutting layer; the per-service skill
(`doca-argus`, `doca-dms`, `doca-firefly`,
`doca-urom-svc`) supplies the per-service
config schema, paired-workload contract, and "healthy" definition.

## When to load this skill

Load this skill when the user is doing **hands-on container
deployment of any DOCA service** on a BlueField target, or asking a
cross-service deployment question that is not specific to one
service's config schema. Concretely:

- Dropping a YAML pod spec into the documented static-pod manifests
  directory on the BlueField Arm so kubelet standalone schedules the
  pod and runs the DOCA service container.
- Inspecting pod status, container logs, and the documented
  liveness signal for any supported in-bundle DOCA service container
  — Argus, DMS, Firefly, or UROM service — so the
  agent answers "did the container come up, and is the service
  inside actually ready" the same way for every service.
- Walking the smoke-before-bulk loop (pod reaches `Running`;
  ENTRYPOINT logs are clean; service answers a trivial liveness
  probe) BEFORE the BlueField is put under workload.
- Diagnosing a deployment that is misbehaving — pod-spec YAML is in
  the directory but the pod never schedules; pod schedules but
  image-pull fails; image pulls but container ENTRYPOINT
  immediately exits; container runs but the service inside never
  answers; container is in a restart loop after a config edit; a
  volume mount the pod spec names is missing on the host; a network
  policy or host-firewall rule is blocking the service.
- Cross-service questions: *"can I have DMS and Firefly on the
  same BlueField"*, *"how do I list every DOCA service pod that is
  currently running"*, *"what is the documented stop / restart
  semantics if I edit a pod-spec file in place"*.

Do **not** load this skill for per-service config schema questions
(those belong to the matching per-service skill); for installing
DOCA itself or preparing the BlueField env (use
`doca-setup/SKILL.md`); for library-API
questions (use the matching `libs/<library>` skill); or for general
Kubernetes-cluster operations (this skill covers kubelet *standalone*
mode on the BlueField, not a full Kubernetes control plane).

## What this skill provides

This is a **thin loader**. Substantive material lives in two
companion files:

- the capabilities companion — the cross-cutting DOCA container-deployment
  runtime contract on the BlueField (kubelet standalone agent on
  BlueField Arm watching a documented static-pod manifests
  directory; YAML pod-spec drop is the unit of operator input; the
  same pattern applies across every DOCA service), the BlueField
  preconditions (DOCA install, container runtime, BFB version,
  per-service firmware slot when the service emulates a device,
  image-pull reachability to NGC, host-OS permissions), the
  observability surface (kubelet status, container logs, service-
  side liveness signal — three layers, each with its own owner),
  the cross-cutting error taxonomy (pod-spec syntax → pod
  scheduling → image pull → runtime → volume mount → network policy
  → version → cross-cutting host) covering exactly eight layers, and the
  safety policy (smoke before bulk; failed pod is high-stakes —
  clear the root cause before letting kubelet restart-loop the
  pod; do NOT invent pod-spec field names / kubelet flags / image
  tags from memory).
- the tasks companion — step-by-step workflows for the in-scope deployment
  verbs: `configure`, `build`, `modify`, `run`, `test`, `debug`,
  plus a `Deferred task verbs` block routing per-service config
  questions, host-firmware-slot work, paired-workload work, and
  full-Kubernetes-cluster work out to their owning skills.

The skill assumes a BlueField target where DOCA is already installed
on the Arm side, the BlueField OS image ships kubelet standalone +
the container runtime per the public DOCA Container Deployment
Guide, and the operator has the host-OS permissions that guide
names. It does not cover installing DOCA — that path goes through
`doca-setup/SKILL.md` — and it does not
re-document the per-service config schema, which is the canonical
concern of each DOCA service's public guide reached through
`doca-public-knowledge-map/SKILL.md`.

## Loading order

1. Read this skill first to confirm the user's question is in
   scope (cross-cutting deployment runtime, NOT a per-service
   config-schema question).
2. **For the kubelet-standalone-mode runtime shape, the static-pod
   manifests directory rule, the host-OS / BFB / firmware-slot /
   image-pull preconditions, the eight-layer error taxonomy, the
   observability surface, and the safety / smoke-before-bulk
   policy, see the capabilities companion.**
3. **For step-by-step workflows — configure, build, modify, run,
   test, debug — see the tasks companion.**

## Related skills

- `doca-public-knowledge-map/SKILL.md`
  — public Container Deployment Guide, per-service guides, and
  NGC. Quote documented paths and tags from there; do not invent
  them.
- `doca-setup/SKILL.md` — env and install on the
  BlueField target, including the recognize front door that
  chooses this skill vs bare-metal.
- `doca-bare-metal-deployment/SKILL.md`
  — the sibling binary-launch path.
- `doca-debug/SKILL.md` — cross-cutting debug
  ladder this runtime's pod / image / ENTRYPOINT layers sit on.
- `doca-version/SKILL.md` — four-way match and
  container-tag overlay.
- `doca-structured-tools-contract/SKILL.md`
  — prefer structured status when present.
- Per-service overlays:
  `doca-argus/SKILL.md`,
  `doca-dms/SKILL.md`,
  `doca-firefly/SKILL.md`,
  `doca-urom-svc/SKILL.md`.
- `doca-programming-guide/SKILL.md`
  — program-side discipline when a service surfaces a library
  error.
