# vllm-automantis: worker integration

Use this package to adapt admission concurrency for a vLLM batch worker.

1. Pick an integration path: import the Python library, use the `vllm-automantis` CLI, or install the optional `mcp` extra and launch `vllm-automantis-mcp` over stdio.
2. Prefer PyPI: install the library/CLI with `pip install "vllm-automantis"`, or the MCP server with `pip install "vllm-automantis[mcp]"`. For local development use `pip install -e .` or `pip install -e ".[mcp]"`; for a checkout use `pip install ".[mcp]"`. Direct GitHub installation is `pip install "vllm-automantis[mcp] @ git+https://github.com/CrypticRiji/vllm-automantis.git"`. The package can also be vendored from `vllm_automantis/controller.py`.
3. Poll the worker's local Prometheus `/metrics` endpoint every 5–10 seconds. Feed the parsed `generation_tokens_total`, `num_preemptions_total`, and `gpu_cache_usage_perc` values to `AutoMantisController.update_metrics()`.
4. Use `decision.target` as the maximum number of newly admitted jobs. A semaphore can cap overall resources; pair it with an admission gate because a normal semaphore's capacity cannot be resized safely.
5. On a lower target, stop admitting work until active jobs drain below the new target. Never cancel active requests just to enforce the target.
6. Log `decision.format_log()` when `decision.changed` is true. Preserve controller state and the worker's own progress state across metric polls.

For workers that cannot import Python, `vllm-automantis run --metrics-url URL --state-file PATH -- COMMAND` publishes the latest `target_concurrency` as JSON and exports the path in `VLLM_AUTOMANTIS_STATE_FILE`. Add `--aggressive` to `monitor` or `run` for `+6` below 65% KV, `+4` from 65% to below 75%, and `+2` from 75% to below 82%; it defaults to a maximum of 96 and accepts `--max-concurrency` to override. At 82% it holds or throttles; preemption deltas and the hard KV limit still trigger pressure handling. The upshift cooldown shortens after cache remains below 70%. `vllm-automantis monitor --json` is suitable for consuming recommendations from stdout. MCP clients can call the three tools in `vllm-automantis-mcp`.

Defaults are hardware-agnostic. Set `gen_tok_high` and `gen_tok_low` together for known limits, or leave both unset for learned thresholds. `examples/basic_async_worker.py` is the reference integration.
