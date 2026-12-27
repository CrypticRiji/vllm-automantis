# vLLM_automantis

![vLLM_automantis Before and After](assets/vllm-automantis-before-after.gif)

Lightweight hysteresis-based concurrency controller for **vLLM** batch jobs.  
Prevents **KV-cache thrashing** and **preemption storms** on mixed-length prompts — without wasting paid GPU time.

## The Problem

When running large batch jobs (translations, summarization, synthetic data, bulk extraction) against vLLM with **mixed prompt/document lengths**, static concurrency always loses:

- **Too high:** long documents fill the KV-cache (`90%+`), triggering vLLM preemptions, redundant recomputations, and tanking effective throughput.
- **Too low:** short documents leave the GPU underutilized while you're still paying full hourly compute.

## The Solution

`vLLM_automantis` polls vLLM's local Prometheus `/metrics` endpoint and dynamically adjusts your worker's concurrency (`asyncio.Semaphore` / job limit) using a **hysteresis feedback loop**:

- **Hard throttle (`-4` jobs):** when `preemptions_delta > 0` or `KV cache >= 85%`
- **Soft throttle (`-2` jobs):** when generation throughput crosses its configured or learned high threshold
- **Gentle scale-up (`+2` jobs):** only when `preemptions_delta == 0`, `KV cache <= 75%`, and generation throughput is below its low threshold
- **Deadband (hold):** keep concurrency steady inside the sweet spot so the controller doesn't oscillate

By default, throughput thresholds are learned from the highest observed stable rate, with high/low thresholds at 90%/78% of that peak. Cache pressure and preemptions remain the primary hardware-independent signals. No external API or runtime dependency is required; the controller is a small CPU-side loop beside vLLM.

## Real-World Snapshot (AdamantisOS i18n Pipeline)

Empirical A100-SMX preset and observations from a live translation batch (these values are an example, not defaults for other GPUs):

| Setting / observation | Value |
| --- | --- |
| Preset concurrency bounds | `min=12`, `max=42` |
| Throughput high / low | `490 / 430 tok/s` |
| KV cache high / low | `85% / 75%` |
| Observed pressure point | Around `500 generation tok/s`; long documents raised KV use and preemptions sooner than short chunks |

## Quickstart

Install from a checkout with `python -m pip install -e .`, then use the controller to adjust how many new jobs are dispatched. Already active requests should be allowed to finish when the target decreases.

```python
from vllm_automantis import AutoMantisController

controller = AutoMantisController()  # generic defaults: concurrency 1..32, start 4
```

See [`examples/basic_async_worker.py`](examples/basic_async_worker.py) for a runnable async worker and Prometheus polling loop.

### Configuration

The class accepts matching keyword arguments, so applications can load environment variables using their preferred configuration library:

| Setting | Default | Meaning |
| --- | --- | --- |
| `MIN_CONCURRENCY` | `1` | Lowest target |
| `MAX_CONCURRENCY` | `32` | Highest target |
| `INITIAL_CONCURRENCY` | `4` | Starting target |
| `KV_HIGH` | `0.85` | Throttle at or above this cache fraction |
| `KV_LOW` | `0.75` | Allow scale-up at or below this cache fraction |
| `GEN_TOK_HIGH` | unset | Optional fixed throughput throttle threshold |
| `GEN_TOK_LOW` | unset | Optional fixed throughput scale-up threshold; set together with high |
| `COOLDOWN_S` | `12` | Minimum time between target changes |
| `POLL_INTERVAL_S` | `7` in example | Metrics polling cadence |

When both generation thresholds are set (for example `490` and `430` on the A100-SMX pipeline), fixed limits are used. When neither is set, the stable peak is learned and thresholds are derived at 90% high and 78% low.

## Assets

The visual placeholder is `assets/vllm-automantis-before-after.gif`. Add the final GIF or PNG at this path when ready.

## License

MIT. Built from operational experience in the AdamantisOS i18n pipeline. [adamantis.earth](https://adamantis.earth)
