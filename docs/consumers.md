# Consumers

> **Dormant since 2026-11-30.** No llmCLI endpoint serves these consumers today: the NATS
> worker (#153) and the LiteLLM proxy on `:18091` (#156) are disabled in
> `deploy/quadlet.toml`, and the M₁ cloud gateway (roxabi-factory) has been stopped since
> 2026-09-05 and is archived. The integrations below are kept as reference for a re-enable →
> [QUADLET-DEPLOYMENT.md § 0](QUADLET-DEPLOYMENT.md#0-re-enabling).

## lyra

```python
ModelConfig(
    backend="litellm",
    model="openai/qwen3.6-35b-a3b-tq3",
    base_url="http://roxabitower.lan:8091/v1",
    api_key=os.environ["LLMCLI_API_KEY"],
)
```

Per-agent routing via `ModelConfig.base_url`. LiteLLM's native fallback list handles graceful degrade when local is off.

## claude-code (ccl / ccp aliases)

`~/.claude/settings.json.local` points `ANTHROPIC_BASE_URL` at the LiteLLM proxy (`:18091`), which forwards OpenAI-format requests to `llama-server`. Aliases `ccl` / `ccp` / `cccl` / `cccp` select local vs prod and normal vs fast model. They only work against a re-enabled proxy, and `ccp` / `cccp` targeted the M₁ gateway, archived with roxabi-factory — see [guides/claude-code-aliases.md](guides/claude-code-aliases.md).

### Native Fireworks thinking (`ccfk` alias)

The `ccfk` alias routes through the proxy's `/fw-anthropic` pass-through to the Fireworks
native Anthropic-compatible endpoint with extended thinking enabled. The alias is
**keyless** — `FIREWORKS_API_KEY` stays on the server inside `~/.roxabi/llmcli/env/proxy.env`
and is never required in the client environment.

The operator's `ccfk` targeted the M₁ gateway (`roxabituwer:18091/fw-anthropic`), stopped
since 2026-09-05 with roxabi-factory. On 2026-11-30 it was commented out, together with the
other `:18091` aliases (`cnfk`, `cnd`, `ccd`), in `Roxabi/roxabi-claude-config` (`00aeef9`).
It only works again against a re-enabled proxy whose `proxy-base.yaml` configures the
`/fw-anthropic` pass-through.

See `docs/QUADLET-DEPLOYMENT.md` (Fireworks forwarder section) for enable/disable steps.
