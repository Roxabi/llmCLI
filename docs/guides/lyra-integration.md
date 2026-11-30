---
title: Lyra Integration via LiteLLM
description: How lyra agents consume llmCLI-served models using LiteLLM as a library, with per-agent routing and automatic fallback.
---

# Lyra Integration via LiteLLM

> **Dormant since 2026-11-30.** The fleet planner deploys neither the NATS worker (#153),
> which launches `llama-server` on `llmcli swap`, nor the LiteLLM proxy (#156)
> (`disabled = true` in `deploy/quadlet.toml`). M₁ (`roxabituwer`) is not an `llm-worker`
> host and serves no local model, so the `roxabituwer.lan:8091` routes below have no target
> even after a re-enable. Kept as reference; re-enable →
> [QUADLET-DEPLOYMENT.md § 0](../QUADLET-DEPLOYMENT.md#0-re-enabling).

## Status

The llmCLI side of this integration is complete (Slice V6, T6.1). The lyra-side changes —
`ModelConfig` support for OpenAI-compatible backends — are tracked in
[Roxabi/lyra#665](https://github.com/Roxabi/lyra/issues/665). **This integration is
blocked on that PR landing.** The validation section at the bottom of this document will be
filled in once lyra#665 ships.

---

## Architecture

```mermaid
flowchart TD
    subgraph roxabitower["roxabitower (dev, RTX 5070 Ti)"]
        llmd_local["llmCLI daemon\n:8091 (AF_UNIX socket)"]
        ls_local["llama-server-tq3\n:8091 /v1\nQwen3.6-35B-A3B-TQ3_4S"]
    end

    subgraph roxabituwer["roxabituwer (prod, RTX 3080)"]
        llmd_prod["llmCLI daemon\n:8091 (AF_UNIX socket)"]
        ls_prod["llama-server\n:8091 /v1\nQwen3-8B-Q4"]
    end

    subgraph lyra_hub["lyra hub (roxabituwer)"]
        agent_main["main agent\nModelConfig base_url=roxabitower"]
        agent_sub["sub-agent\nModelConfig base_url=roxabituwer"]
        litellm_lib["LiteLLM library\n(not the :4000 proxy)"]
    end

    anthropic["Anthropic API\n(external fallback)"]

    agent_main -->|"openai/qwen3_6-35b-a3b-tq3"| litellm_lib
    agent_sub  -->|"openai/qwen3-8b-q4"| litellm_lib

    litellm_lib -->|"primary"| ls_local
    litellm_lib -->|"fallback 1"| ls_prod
    litellm_lib -->|"fallback 2 (external)"| anthropic

    llmd_local --> ls_local
    llmd_prod  --> ls_prod
```

lyra uses LiteLLM **as a library** (`import litellm`), not via the LiteLLM proxy (`:18091`,
dormant; formerly `:4000`) that the claude-code aliases used. Each agent receives a
`ModelConfig` at init time. LiteLLM's native `fallbacks` list handles automatic degrade when
a host is unreachable — no custom retry logic needed in lyra.

---

## What llmCLI Is (and Is Not) to Lyra

lyra does **not** import llmCLI as a Python package. There is no `pip install llmcli`
or `uv` source dep in lyra's `pyproject.toml`. llmCLI is a **service** — lyra talks to it
over HTTP (OpenAI-compatible `/v1` endpoint). The relationship is the same as lyra's
relationship to voiceCLI's TTS server: a long-running process on the LAN that lyra calls
via an HTTP client.

Other lyra dependencies (`voicecli`, `roxabi-vault`) are installed from GitHub sources in
`lyra/pyproject.toml` — llmCLI does not follow this pattern.

---

## Environment Setup

### 1. LLMCLI_API_KEY

`LLMCLI_API_KEY` must be present in lyra's runtime environment. It is the bearer token
that `llama-server` validates on each request.

**Local dev (`roxabitower`):** add to `~/projects/lyra/.env`:

```bash
# ~/projects/lyra/.env
LLMCLI_API_KEY=$(cat ~/.roxabi/llmcli/api_key)
```

**Prod (`roxabituwer`):** set in the Quadlet env file `~/.roxabi/llmcli/env/proxy.env`
(or factory hub env if routing through factory):

Then set the var on prod:

```bash
LLMCLI_API_KEY=<the-same-key-in-~/.roxabi/llmcli/api_key>
```

The key value on both hosts must match the key that `llmcli serve` is configured to
accept (`LLMCLI_API_KEY` in the llmCLI catalog's `api_key_env` field).

### 2. llmCLI must be running

lyra makes no attempt to start llmCLI. Before starting lyra, the target host needs a loaded
model. The stack is dormant since 2026-11-30, so on M₂:

1. Restore the proxy, then the NATS worker, with
   [QUADLET-DEPLOYMENT.md § 0](../QUADLET-DEPLOYMENT.md#0-re-enabling): proxy healthy
   before the worker starts.
2. Load the model — the worker launches `llama-server` on `swap`, not at start. `swap` is
   a NATS request from the operator CLI, which needs the hub URL, operator credentials and
   a target the worker answers to
   ([remote-worker.md § Operator CLI NATS config](../deploy/remote-worker.md#operator-cli-nats-config)):

   ```bash
   WORKER_HOST=$(podman container inspect --format '{{.Config.Hostname}}' llmcli-nats-worker)
   llmcli swap --host "$WORKER_HOST" qwen3_6-35b-a3b-tq3
   llmcli status --host "$WORKER_HOST"
   ```

---

## Per-Agent Routing

Each lyra agent specifies its preferred model via `ModelConfig`. The `base_url` field
selects which host serves the request. `model` uses the `openai/` prefix so LiteLLM
treats the endpoint as an OpenAI-compatible server.

### Example 1: main agent on local (heavy model)

```python
# lyra/.../agents/main_agent.py
from lyra.config import ModelConfig

config = ModelConfig(
    backend="litellm",
    model="openai/qwen3_6-35b-a3b-tq3",
    base_url="http://roxabitower.lan:8091/v1",
    api_key=os.environ["LLMCLI_API_KEY"],
)
```

This routes to the TurboQuant `llama-server-tq3` instance on `roxabitower` serving
`Qwen3.6-35B-A3B-TQ3_4S` (12.4 GiB VRAM). Use for tasks that benefit from the larger
reasoning budget — code, planning, multi-step chains.

### Example 2: lightweight sub-agent on prod

```python
# lyra/.../agents/classifier.py
config = ModelConfig(
    backend="litellm",
    model="openai/qwen3-8b-q4",
    base_url="http://roxabituwer.lan:8091/v1",
    api_key=os.environ["LLMCLI_API_KEY"],
)
```

This routes to the vanilla `llama-server` on `roxabituwer` serving `Qwen3-8B-Q4` (6 GiB
VRAM). Use for classification, intent detection, and fast routing tasks that do not need
the 35B model.

### Example 3: fallback chain (local → prod → Anthropic)

```python
# lyra/.../agents/resilient_agent.py
config = ModelConfig(
    backend="litellm",
    model="openai/qwen3_6-35b-a3b-tq3",
    base_url="http://roxabitower.lan:8091/v1",
    api_key=os.environ["LLMCLI_API_KEY"],
    fallbacks=[
        {
            "model": "openai/qwen3-8b-q4",
            "base_url": "http://roxabituwer.lan:8091/v1",
            "api_key": os.environ["LLMCLI_API_KEY"],
        },
        {
            "model": "claude-3-5-haiku-20241022",
            "api_key": os.environ["ANTHROPIC_API_KEY"],
        },
    ],
)
```

LiteLLM's native fallback list activates when the primary returns a connection error or
5xx. The order is: local heavy model → prod small model → Anthropic hosted (external).
No lyra code changes are needed when the local host is off — LiteLLM handles degrade
transparently.

---

## Fallback Configuration

The `fallbacks` parameter follows LiteLLM's standard format. Each entry is a dict with
the same fields as the primary `ModelConfig`. LiteLLM retries in order on:

- `openai.APIConnectionError` (host unreachable)
- `openai.APIStatusError` with status 5xx

It does **not** fall back on 4xx errors (bad request, auth failure) — those surface
immediately.

Pattern for prod-always-on lyra deployments:

```python
fallbacks=[
    # Fallback 1: prod small model (always-on Quadlet unit)
    {
        "model": "openai/qwen3-8b-q4",
        "base_url": "http://roxabituwer.lan:8091/v1",
        "api_key": os.environ["LLMCLI_API_KEY"],
    },
    # Fallback 2: Anthropic external (billing, but never unreachable)
    {
        "model": "claude-3-5-haiku-20241022",
        "api_key": os.environ["ANTHROPIC_API_KEY"],
    },
]
```

Remove the Anthropic fallback if you want hard failures when both local hosts are off
(useful during testing to detect misconfiguration early).

---

## Agent Routing Table

| Agent | Primary model | Primary host | Fallback 1 | Fallback 2 |
|---|---|---|---|---|
| `main` (planning, code) | `qwen3_6-35b-a3b-tq3` | `roxabitower.lan:8091` | `qwen3-8b-q4` (prod) | Anthropic |
| `telegram_adapter` | `qwen3-8b-q4` | `roxabituwer.lan:8091` | Anthropic | — |
| `discord_adapter` | `qwen3-8b-q4` | `roxabituwer.lan:8091` | Anthropic | — |
| `classifier` / routing | `qwen3-8b-q4` | `roxabituwer.lan:8091` | — | — |
| `memory_writer` | `qwen3_6-35b-a3b-tq3` | `roxabitower.lan:8091` | `qwen3-8b-q4` (prod) | — |

The table above reflects the intended routing once lyra#665 lands. Adapter agents run on
prod and are served by the always-on prod model; the main reasoning agent prefers the
local heavy model with a prod fallback.

---

## Environment Variables Reference

| Variable | Required | Where set | Description |
|---|---|---|---|
| `LLMCLI_API_KEY` | Yes | `~/.roxabi/llmcli/env/proxy.env` | Bearer token for llama-server auth |
| `ANTHROPIC_API_KEY` | Yes (if Anthropic fallback) | `~/.roxabi/llmcli/env/proxy.env` | Anthropic hosted fallback |

Neither is committed to the repo — managed via env files referenced by Quadlet units.

---

## Validation (TODO: fill in after lyra#665)

> This section is a placeholder. It will be filled in when [lyra#665](https://github.com/Roxabi/lyra/issues/665) ships and the
> integration can be demonstrated end-to-end.

Expected test sequence (T6.2 sentinel):

```bash
# With roxabitower serving:
cd ~/projects/lyra
uv run pytest tests/test_llmcli_agent.py -v

# With roxabitower offline (local serve stopped):
make llm stop     # on roxabitower
uv run pytest tests/test_llmcli_agent.py -v   # expect fallback path to prod
```

Both runs should exit 0 with no ERROR-level log lines.

---

## Cross-References

- [Deployment runbook](./deployment.md) — bring up llmCLI on prod, register with supervisor
- [Claude Code aliases](./claude-code-aliases.md) — the proxy-based path used by claude-code (distinct from this library path)
