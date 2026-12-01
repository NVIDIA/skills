# Running in Docker — container launch, mounts & permissions

The `paidf-anomalygen` image runs as a **non-root baked-in user**
(`USER anomalygen`, `uid=10000`), independent of your host uid. Docker does
**not** remap uids on bind mounts by default, so a host directory owned by
your uid is **not writable by uid 10000**. The container fails the instant it
tries to *create* a file/subdir inside such a mount — kernel checks write+exec
on the **parent** dir. This surfaces early at Phase 0 (HF writes
`stored_tokens` into `HF_HOME`) and again at Phase 2 (AMP creates
`<name>/amp/<sample>/…` under `ag_inference/`). Any single host-owned ancestor
in a runtime-created subtree breaks creation.

**Recommended: run with your full host identity.** Outputs end up owned by you,
no host `chmod` needed. The identity variables, group mapping, and
writable cache redirects are mandatory for *this* image:

```bash
set -a; source /path/to/.env; set +a   # omit if already exported
WORK=/abs/path/to/run        # holds home/, checkpoints/, results/, ag_inference/, ag_configs/
mkdir -p "$WORK"/{home,checkpoints,results,ag_inference,ag_configs}
docker run -d --name agrun --gpus all \
  --user "$(id -u):$(id -g)" \
  -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e HOME=/tmp \     `# ① uid must resolve to a name`\
  -v /etc/group:/etc/group:ro \
  -e HF_HOME=/work/home/hf \                                    `# ② redirect all caches to a writable mount`\
  -e XDG_CACHE_HOME=/work/home/.cache -e TRITON_CACHE_DIR=/work/home/.triton \
  -e TORCHINDUCTOR_CACHE_DIR=/work/home/.inductor -e MPLCONFIGDIR=/work/home/.mpl \
  -e HF_TOKEN \
  -v "$WORK/home:/work/home" \
  -v "$WORK/checkpoints:/workspace/paidf-anomalygen/checkpoints" \
  -v "$WORK/results:/workspace/paidf-anomalygen/results" \
  -v "$WORK/ag_inference:/workspace/paidf-anomalygen/ag_inference" \
  -v "$WORK/ag_configs:/workspace/paidf-anomalygen/ag_configs" \
  <image> sleep infinity
```

Both companions are load-bearing:

| Flag | Omit it and… |
|---|---|
| `--user $(id -u):$(id -g)` | container stays uid 10000 → can't write host mounts (the original error). |
| `-e USER="$(id -un)" -e LOGNAME="$(id -un)"` | user-discovery code does not receive the submitting host identity, and your uid has no name in the image → **Phase 4 eval crashes** in `torch.compile` (`getpass.getuser()` → `KeyError: getpwuid(): uid not found`). |
| `-v /etc/group:/etc/group:ro` | your gid has no group name in the image. |
| `-e HOME=/tmp` + cache vars | real `HOME` (`/home/anomalygen`) is uid 10000's → HF / triton / inductor / matplotlib caches hit a fresh `EACCES`. |

The uid still has no entry in the image's passwd file; `getpass.getuser()` reads
`LOGNAME`/`USER` first, so it never looks there. A tool that looks the uid up in
the passwd database directly would still fail with `getpwuid(): uid not found`;
use the uid-10000 fallback below if that happens.

**Fail-fast preflight** (run before Phase 0 — catches the mismatch in seconds
instead of mid-Phase 2):

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e HOME=/tmp \
  -v /etc/group:/etc/group:ro \
  -v "$WORK/ag_inference:/mnt" <image> \
  bash -lc 't=$(mktemp -d /mnt/.wtest.XXXXXX) && mkdir -p "$t/a/b" && rm -rf "$t" && echo OK \
            || { echo "mount not writable by uid $(id -u)"; exit 1; }'
```

**Fallback (only when you cannot use `--user`** — e.g. shared host where output
files *must* stay owned by uid 10000): keep the container at uid 10000 and make
each **mount root** writable by it — `sudo chown -R 10000:10000 "$WORK"` (or
`chmod -R 777 "$WORK"`). Apply it to the mount **root**, never just leaf output
dirs: the pipeline creates deep subtrees (`amp/<sample>/`, `rounds/round_NN/`,
`regens/regen_NN/`) at runtime, and one host-owned ancestor anywhere breaks it.
