# vLLM Server Setup for Vision-Language Models

Use this reference only when the parent `SKILL.md` points here for the current task. If this file conflicts with current `SKILL.md`, `skill_info.yaml`, schemas, or platform/model skills, the current authoritative source wins.

## Contents

- 1. Prerequisites
- 2. Install vLLM
  - Option A — Docker (default, recommended)
  - Option B — `pip` (host install, advanced)
- 3. Pick a VLM checkpoint
- 4. Launch the server
  - Option A — Docker (default, recommended)
  - Option B — `pip` install (host launch, advanced)
  - Reaching the server from another host (only when the user asks)
- 5. Verify the endpoint
- 6. Wire the server into the pipeline
- Common issues


This guide walks the user through standing up a self-hosted [vLLM](https://github.com/vllm-project/vllm) server that exposes an OpenAI-compatible `/v1/chat/completions` endpoint for vision-language models (VLMs). Once the server is running, point the pipeline at it with `vlm.backend: "openai"` and the matching `base_url` / `model_name` / `api_key` values.

## 1. Prerequisites

- NVIDIA GPU(s) with enough VRAM for the chosen VLM (≥24 GB for 7-8B-class models, ≥80 GB for 32B+ models; tensor-parallel across multiple GPUs is supported via `--tensor-parallel-size`).
- A recent NVIDIA driver and `nvidia-container-toolkit` (for the recommended Docker path).
- Docker (recommended). Python ≥ 3.10 is only needed for the optional host install path.
- For gated HuggingFace repos: a `HF_TOKEN` with access to the model.

## 2. Install vLLM

**Default: Docker (Option A).** Use it unless you have a specific reason to install on the host — Docker pins a known-good CUDA/PyTorch/vLLM combination and avoids local environment drift. The `pip` path (Option B) is provided for advanced users who need to patch vLLM, debug locally, or run on a system where Docker is not available.

### Option A — Docker (default, recommended)

```bash
docker pull vllm/vllm-openai:latest
```

### Option B — `pip` (host install, advanced)

```bash
pip install --upgrade "vllm>=0.7.0"
```

## 3. Pick a VLM checkpoint

vLLM supports many vision models; the pipelines just need an OpenAI-compatible chat-completions endpoint that accepts image inputs. Common picks:

| Model | HuggingFace repo | Notes |
|-------|------------------|-------|
| Qwen3-VL-8B-Instruct | `Qwen/Qwen3-VL-8B-Instruct` | Newer Qwen3 family |
| Qwen3-VL-235B-A22B-Instruct | `Qwen/Qwen3-VL-235B-A22B-Instruct` | MoE; requires serious hardware |

If the chosen repo is gated, accept its license on the HuggingFace web UI first, then make `HF_TOKEN` available in your session before launching.

## 4. Launch the server

Use the launcher that matches the install path. Both commands serve an OpenAI-compatible API at `/v1` on `127.0.0.1:8000`, so the server is reachable from this host only and needs no key. **Prefer Option A (Docker)** unless you installed via `pip` in Section 2.

### Option A — Docker (default, recommended)

```bash
set -a; source /path/to/.env; set +a   # omit if already exported
docker run --runtime nvidia --gpus all \
    -p 127.0.0.1:8000:8000 \
    -e HF_TOKEN \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:latest \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --served-model-name Qwen/Qwen3-VL-8B-Instruct \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.9 \
    --media-io-kwargs '{"video": {"num_frames": -1, "fps": -1}}'
```

### Option B — `pip` install (host launch, advanced)

```bash
set -a; source /path/to/.env; set +a   # omit if already exported

vllm serve Qwen/Qwen3-VL-8B-Instruct \
    --host 127.0.0.1 \
    --port 8000 \
    --dtype bfloat16 \
    --served-model-name Qwen/Qwen3-VL-8B-Instruct \
    --tensor-parallel-size 1 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9 \
    --media-io-kwargs '{"video": {"num_frames": -1, "fps": -1}}'
```

Key flags:

- `--served-model-name <NAME>` — value to use later for `vlm.openai.model_name`. Defaults to the full HF repo path if omitted.
- `--tensor-parallel-size <N>` — number of GPUs to shard the model across.
- `--max-model-len <N>` — context window; image tokens count against this, so leave headroom for multi-image prompts.
- `--limit-mm-per-prompt image=<N>` — max images per request. Bump it if a prompt sends multiple images.
- `--gpu-memory-utilization <0..1>` — lower (e.g. `0.85`) if you hit OOM at load time.

The first launch downloads weights to `~/.cache/huggingface`; expect several minutes for 7B+ models.

### Reaching the server from another host (only when the user asks)

Keep the loopback default unless the user asks for a server that other machines can reach. First choice: leave the server as it is and forward the port from the other machine over SSH. That opens no port and needs no key. Run this on the other machine and keep `base_url` at `http://localhost:8000/v1` there:

```bash
ssh -N -L 8000:localhost:8000 <user>@<server-host>
```

Open the port only when the user asks for that. A port that other machines can reach must require a key, and the launch must stop when the key is missing:

1. The key is the environment variable `VLLM_API_KEY`, which vLLM reads itself; it has the same effect as the `--api-key` option. The user chooses the value and keeps it in their env file. If the variable is not set, name it and stop: do not ask for the value in chat, do not make one up, and do not open the env file to look at it.
2. Put this line directly before the launch command, in the same bash call. It stops the launch when the variable is unset or empty:

   ```bash
   : "${VLLM_API_KEY:?is not set. Without it the server would start with no key. Ask the user to add VLLM_API_KEY to their env file, source that file in this call, and run again.}"; export VLLM_API_KEY
   ```

3. Option A: replace `-p 127.0.0.1:8000:8000` with `-p <server-ip>:8000:8000` and add the line `-e VLLM_API_KEY \` under `-e HF_TOKEN \`. Option B: replace `--host 127.0.0.1` with `--host <server-ip>`. `<server-ip>` is the address of the one network interface the other machines use. Do not pass the key as an `--api-key` argument: a value passed that way shows in the process list and, on older vLLM releases, in the server's start-up log.
4. Before reporting the server as ready, check that it refuses a request that has no key. Run the command after the log line `Application startup complete.` (Section 5). It prints `401` when the key is enforced. When it prints `200`, stop the server. `000` means the server is not answering yet: wait and run it again.

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' http://<server-ip>:8000/v1/models
   ```

The key does not cover every route. vLLM checks it on `/v1` (current releases also on `/v2`, `/inference` and `/cohere`) and leaves the rest open, among them `/health`, `/metrics` and `/invocations`; `/invocations` runs the same inference without a key. So keep the port on a trusted network or behind a firewall. For the checks in Section 5, use `http://<server-ip>:8000` in place of `http://localhost:8000` and give `curl` the key on standard input, not on its command line. Do not add `-v`, which prints the header:

```bash
printf 'Authorization: Bearer %s\n' "$VLLM_API_KEY" | curl -s -H @- http://<server-ip>:8000/v1/models
```

vLLM reads `VLLM_API_KEY` whenever it is exported, so with Option B a shell that has the variable set starts the server with that key on the loopback default as well. The clients then need the key too.

## 5. Verify the endpoint

Wait for the log line `Application startup complete.`, then sanity-check the server.

List served models:

```bash
curl http://localhost:8000/v1/models
```

Send a minimal vision request:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3-VL-8B-Instruct",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/640px-Cat03.jpg"}},
                {"type": "text", "text": "Describe this image in one sentence."}
            ]
        }],
        "max_tokens": 128
    }'
```

A non-empty `choices[0].message.content` in the response confirms the server is ready.

## 6. Wire the server into the pipeline

Once verified, collect these three values from the running server and pass them to the pipeline spec:

- `base_url` — e.g. `http://localhost:8000/v1` (no `/chat/completions` suffix). `localhost` means this host. The pipeline runs in a container, so start that container with `--network host`, or attach it and the vLLM container to one Docker network (see `tao-run-on-docker`, Networks) and use the vLLM container's name as the host. Neither opens the port to other machines. If vLLM runs on another host, reach it as described under "Reaching the server from another host" and set `base_url` to `http://localhost:8000/v1` (SSH forward) or `http://<server-ip>:8000/v1` (opened port).
- `model_name` — must match `--served-model-name` exactly.
- `api_key` — the OpenAI SDK requires a non-null string. A loopback-only server started without a key ignores it, so keep `"EMPTY"`. For a server that requires a key, keep `"EMPTY"` in the spec file and do not write the value into any file. Pass it when the pipeline starts, as one more override that names the variable, with the same prefix as the other overrides in this skill's `SKILL.md`: `<prefix>.vlm.openai.api_key="$VLLM_API_KEY"`. This puts the value in the pipeline's process arguments, the same as the Gemini key override in this skill's `SKILL.md`. Copy the prefix exactly: the pipeline prints the whole override, value included, when the key path is wrong.

YAML snippet:

```yaml
vlm:
  backend: "openai"
  openai:
    base_url: "http://localhost:8000/v1"
    model_name: "Qwen/Qwen3-VL-8B-Instruct"
    api_key: "EMPTY"                # keep "EMPTY" here; a key the server requires is passed at run time
    temperature: 0.3
    max_tokens: 4096
    timeout: 300
```

## Common issues

| Symptom | Fix |
|---------|-----|
| `CUDA out of memory` on startup | Lower `--max-model-len`, drop `--gpu-memory-utilization` (e.g. `0.85`), pick a smaller model, or raise `--tensor-parallel-size` to spread across more GPUs |
| `Model architectures ['…'] are not supported` | Upgrade vLLM (`pip install -U vllm`) or use a newer Docker tag — VLM support changes per release |
| 401 / 403 during HuggingFace download | Set `HF_TOKEN` in the launch env and accept the model's license on the HuggingFace web UI |
| First request hangs for minutes | The model is still warming up — wait for the `Application startup complete.` log line and a successful `GET /v1/models` |
| `image is too large` / token overflow | Pre-resize images before sending, or raise `--max-model-len` |
| Empty / truncated responses | Raise `vlm.openai.max_tokens` in the pipeline spec; lower `temperature` for more deterministic output |
