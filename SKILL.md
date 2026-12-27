# vllm-automantis: worker integration

Use this package to adapt admission concurrency for a vLLM batch worker.

1. Install the package or vendor `vllm_automantis/controller.py`.
2. Poll the worker's local Prometheus `/metrics` endpoint every 5–10 seconds. Feed the parsed `generation_tokens_total`, `num_preemptions_total`, and `gpu_cache_usage_perc` values to `AutoMantisController.update_metrics()`.
3. Use `decision.target` as the maximum number of newly admitted jobs. A semaphore can cap overall resources; pair it with an admission gate because a normal semaphore's capacity cannot be resized safely.
4. On a lower target, stop admitting work until active jobs drain below the new target. Never cancel active requests just to enforce the target.
5. Log `decision.format_log()` when `decision.changed` is true. Preserve controller state and the worker's own progress state across metric polls.

Defaults are hardware-agnostic. Set `gen_tok_high` and `gen_tok_low` together for known limits, or leave both unset for learned thresholds. `examples/basic_async_worker.py` is the reference integration.
