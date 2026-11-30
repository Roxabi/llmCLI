@.claude/stack.yml

# llmCLI

Unified CLI for local LLM serving. OpenAI-compatible HTTP on LAN via `llama.cpp` (vanilla) and `turbo-tan/llama.cpp-tq3` (TurboQuant fork, required for TQ3_4S mixed-quant models). Historically consumed by **lyra** (LiteLLM library) and **claude-code** (via the shared LiteLLM proxy at `:18091`); the Quadlet stack that served them is disabled since 2026-11-30 (see Host Topology).

## Tech Stack

- Python 3.12, managed with `uv` + `hatchling`
- CLI framework: Typer + Rich
- Inference: `llama-server` binaries (vanilla llama.cpp + TurboQuant fork)
- GPU: CUDA 12.8+ for Blackwell (RTX 5070 Ti, sm_120) on dev; CUDA 12.x on prod (RTX 3080, sm_86)
- Linting: `ruff` (line-length 100, target py312)
- Model cache: HuggingFace hub (`~/.cache/huggingface/hub/`) — shared with voiceCLI/imageCLI
- Tag format (release): `llmcli/vX.Y.Z` (Roxabi Convention A)

## Engines

| Engine | Backend binary | Use case |
|---|---|---|
| `llamacpp` | `llama-server` (vanilla) | Standard GGUF — Q4/Q5/Q6 quants |
| `llamacpp_tq3` | `llama-server` (TurboQuant fork) | TQ3_4S mixed-quant — required for Qwen3.6-35B-A3B-TQ3_4S |
| `vllm` | `vllm serve` | Safetensors (NVFP4/GPTQ) — dev only (RTX 5070 Ti); `uv sync --group vllm` |

### Architectural axis

Primary axis of decomposition: **lifecycle_stages** (composition + stability).
axial rule: engines are thin leaves composing stage primitives from `engines/_common.py` and NATS mixins. New engine = +1 file; do NOT re-implement stage logic. See [ADR-006](docs/architecture/adr/006-axis-of-decomposition.mdx).

## Host Topology

**Quadlet stack disabled (2026-11-30).** Both components of `deploy/quadlet.toml` carry `disabled = true`, so the fleet planner (`~/projects/deploy.sh` → `cluster_plan.py`) plans no llmCLI unit on any host:

- NATS worker (`llmcli-nats-worker`) — disabled by #153: its NATS hub on M₁ (`factory-nats`) was unreachable from M₂, then stopped and masked on 2026-11-30.
- LiteLLM proxy (`llmcli`, `:18091`) — disabled by #156, retired by operator decision. Its documented clients include the NATS worker, Hermes (ADR-005) and the claude-code aliases (`docs/guides/claude-code-aliases.md`, `docs/consumers.md`); the aliases only work against a re-enabled proxy.

The manifest only drives the planner: it neither stops nor removes units already installed on a host. Host-side state (stopped units, files parked as `.disabled`) is recorded in projects-meta `ssot/hosts.ssot.md`. The `.container` files stay in `deploy/quadlet/` for a manual opt-in. Re-enable → [docs/QUADLET-DEPLOYMENT.md § 0](docs/QUADLET-DEPLOYMENT.md#0-re-enabling).

Last deployed layout, for reference:

| Host | GPU | VRAM | LLM role (last deployed) | State |
|---|---|---|---|---|
| `roxabituwer` (M₁, prod 24/7) | RTX 3080 | 10 GB (saturée voiceCLI STT+TTS) | LiteLLM proxy cloud passthrough + xAI/Fireworks forwarders, deployed by roxabi-factory — ¬local inference, ¬`llm-worker` | stopped since 2026-09-05 (roxabi-factory archived) |
| `roxabitower` (M₂, dev on-demand) | RTX 5070 Ti | 16 GB | LiteLLM proxy + NATS worker local inference (`llm-worker`) | both disabled 2026-11-30 (#153, #156) |

**Cloud gateway → roxabi-factory, archived**: on 2026-07-01 the M₁ cloud gateway (LiteLLM proxy cloud-passthrough + `llmcli-xai-forwarder`/`llmcli-fw-forwarder`) moved to **roxabi-factory** (`host_roles=["factory-hub"]`). That stack has been stopped on M₁ since 2026-09-05 and roxabi-factory is archived. Since that move, this repo's manifest has covered only the **M₂ local worker + its local proxy** (`llm-worker`). The image (`ghcr.io/roxabi/llmcli`) and forwarder code (`src/llmcli/proxy_forwarder/`, `src/llmcli/auth/`) stay here.

Per-host catalog at `~/.roxabi/llmcli/llmcli.toml`. M₁ catalog = cloud specs (engine="remote"). M₂ catalog = mix cloud + local llama.cpp specs.

## Project Layout

```
llmcli.example.toml       — copy to ~/.roxabi/llmcli/llmcli.toml and customize
src/llmcli/                — détail → `ls src/llmcli/`
  cli/                    — Typer app: pull, serve, stop, status, swap, chat, list, register-proxy, xai, bench
  config.py               — TOML catalog loader (HostSettings + ModelSpec)
  engine.py               — Engine Protocol: start/stop/health/base_url + EngineInstance
  engines/                — llamacpp (vanilla), llamacpp_tq3 (TurboQuant), vllm
  support/                — providers catalog + litellm_config.py (catalog → namespaced block in ~/.litellm/config.yaml)
  auth/                   — OAuth credential store (xAI)
  proxy_forwarder/        — OAuth-managed forwarder for LiteLLM upstream calls (xAI, Fireworks)
  nats/                   — NATS worker adapter (lyra.llm.generate.request) + lifecycle
  gpu/                    — VRAM probing, KV-cache overhead estimation
  obs/                    — observability (otel wiring)
deploy/
  quadlet/llmcli.container            — LiteLLM proxy Quadlet (:18091) — disabled
  quadlet/llmcli-nats-worker.container — NATS worker Quadlet (llm-worker hosts) — disabled
  Dockerfile.llm                      — container image build
  quadlet.toml                        — deployment manifest (components, host_roles, secrets)
  install.sh                          — idempotent install script
Makefile                  — install, install-quadlet, lint, test
```

→ [docs/cli.md](docs/cli.md) for full CLI reference.
→ [docs/consumers.md](docs/consumers.md) for consumer integration details.
→ [docs/QUADLET-DEPLOYMENT.md](docs/QUADLET-DEPLOYMENT.md) for container deployment.

## LiteLLM Proxy Integration

llmCLI does **not** own the proxy. `llmcli register-proxy` emits/maintains a namespaced `# --- llmCLI managed block start/end ---` section in `~/.litellm/config.yaml` and calls `make litellm reload`. Never touches other entries (e.g. Fireworks pass-through).

## Key Invariants

- M₁ is always on — never assume local inference is available there.
- M₂ is on-demand — local inference can disappear at any time.
- New engine = +1 file composing `engines/_common.py` — never re-implement stage logic.
- `llmcli register-proxy` only touches the `# --- llmCLI managed block` in `~/.litellm/config.yaml`.
- xAI OAuth: each host holds its **own** grant family — never copy/sync `xai.json` between hosts (shared family → rotation clobber, #114).

## Gotchas

- `llmcli serve` is removed — local serving went through the NATS worker Quadlet (`llmcli-nats-worker`), disabled since 2026-11-30 (see Host Topology).
- `vllm` engine requires `uv sync --group vllm` and is dev-only (M₂).
- TQ3_4S models require the `llamacpp_tq3` engine (TurboQuant fork), not vanilla llama.cpp.
- xAI forwarder `unhealthy` / grok 401 / `auth.x.ai/oauth2/token 400` → dead refresh token; re-auth (headless M₁: `llmcli xai login --manual`). Runbook: [docs/runbooks/xai-oauth-reauth.md](docs/runbooks/xai-oauth-reauth.md).
