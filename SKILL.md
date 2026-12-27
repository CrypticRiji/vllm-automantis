# vllm-automantis: worker integration

Use this package to adapt admission concurrency for a vLLM batch worker.

1. Pick an integration path: import the Python library, use the `vllm-automantis` CLI, or install the optional `mcp` extra and launch `vllm-automantis-mcp` over stdio.
2. Prefer PyPI: install the library/CLI with `pip install "vllm-automantis"`, or the MCP server with `pip install "vllm-automantis[mcp]"`. For local development use `pip install -e .` or `pip install -e ".[mcp]"`; for a checkout use `pip install ".[mcp]"`. Direct GitHub installation is `pip install "vllm-automantis[mcp] @ git+https://github.com/CrypticRiji/vllm-automantis.git"`. The package can also be vendored from `vllm_automantis/controller.py`.
3. Poll the worker's local Prometheus `/metrics` endpoint every 5–10 seconds. Feed the parsed `generation_tokens_total`, `num_preemptions_total`, and `gpu_cache_usage_perc` values to `AutoMantisController.update_metrics()`.
4. Use `decision.target` as the maximum number of newly admitted jobs. A semaphore can cap overall resources; call `RequestAdmissionGate.wait_until_open()` immediately before each vLLM HTTP request. The client gate requires running requests below target, no vLLM waiting requests, current KV below 82%, and projected KV at most 83%; it spaces permits so concurrent workers do not burst on one scrape.
5. On a lower target, stop admitting work until active jobs drain below the new target. Never cancel active requests just to enforce the target.
6. Log `decision.format_log()` when `decision.changed` is true. Preserve controller state and the worker's own progress state across metric polls.

For workers that cannot import Python, `vllm-automantis run --metrics-url URL --state-file PATH -- COMMAND` publishes the latest `target_concurrency`, KV rate, and projected KV as JSON and exports the path in `VLLM_AUTOMANTIS_STATE_FILE`. CLI modes default to a 42-job maximum; override it with `--max-concurrency`. The default KV prediction horizon is six seconds. Projected KV above 83% reduces the target by four and closes client admission; projected 77–83% is a deadband. Scale up only below 77% (+4 below 70%, otherwise +2), with no waiting requests or preemption delta. A fresh waiting queue or preemption reduces the target to 75% and blocks recovery for 25 seconds. `vllm-automantis monitor --json` is suitable for consuming recommendations from stdout. MCP clients can call the three tools in `vllm-automantis-mcp`.

Defaults are hardware-agnostic. Set `gen_tok_high` and `gen_tok_low` together for known limits, or leave both unset for learned thresholds. `examples/basic_async_worker.py` is the reference integration.
