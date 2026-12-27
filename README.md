# vLLM_automantis

[![PyPI](https://img.shields.io/pypi/v/vllm-automantis)](https://pypi.org/project/vllm-automantis/)

![vLLM_automantis Before and After](assets/Gemini_Generated_Gif_automantis.gif)

| Python library | CLI | MCP server |
| --- | --- | --- |
| `pip install "vllm-automantis"`, then import `AutoMantisController` | Install `vllm-automantis`, then run `vllm-automantis monitor` or `run` | `pip install "vllm-automantis[mcp]"`, then `vllm-automantis-mcp` |

Lightweight hysteresis-based concurrency controller for **vLLM** batch jobs.  
Prevents **KV-cache thrashing** and **preemption storms** on mixed-length prompts — without wasting paid GPU time.

## The Problem

When running large batch jobs (translations, summarization, synthetic data, bulk extraction) against vLLM with **mixed prompt/document lengths**, static concurrency always loses:

- **Too high:** long documents fill the KV-cache (`90%+`), triggering vLLM preemptions, redundant recomputations, and tanking effective throughput.
- **Too low:** short documents leave the GPU underutilized while you're still paying full hourly compute.

## The Solution

`vLLM_automantis` polls vLLM's local Prometheus `/metrics` endpoint and dynamically adjusts your worker's concurrency (`asyncio.Semaphore` / job limit) using a **hysteresis feedback loop**:

- **Emergency throttle:** on a new waiting queue, any new preemption, or `KV cache >= 92%`, cut the target to 75% and pause recovery for 25 seconds
- **Pressure throttle (`-4` jobs):** when `KV cache >= 85%` but below 92%
- **Soft throttle (`-2` jobs):** when generation throughput crosses its configured or learned high threshold
- **Gentle scale-up (`+1` or `+2` jobs):** only with an empty queue, no new preemptions, and `KV cache < 75%` (`+2` below 65%, otherwise `+1`)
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

Install from PyPI with `python -m pip install "vllm-automantis"`, then use the controller to adjust how many new jobs are dispatched. For local development, use `python -m pip install -e .`; direct GitHub installation is also available with `python -m pip install "vllm-automantis @ git+https://github.com/CrypticRiji/vllm-automantis.git"`. Already active requests should be allowed to finish when the target decreases.

```python
from vllm_automantis import AutoMantisController

controller = AutoMantisController()  # generic defaults: concurrency 1..32, start 4
```

See [`examples/basic_async_worker.py`](examples/basic_async_worker.py) for a runnable async worker and Prometheus polling loop.

### CLI

Install the base package from PyPI:

```console
python -m pip install "vllm-automantis"
```

For local development or a checkout, use `python -m pip install -e .`; the GitHub source can also be installed directly with `python -m pip install "vllm-automantis @ git+https://github.com/CrypticRiji/vllm-automantis.git"`. Then use the `vllm-automantis` command:

```console
vllm-automantis monitor --metrics-url http://localhost:8000/metrics
vllm-automantis monitor --metrics-url http://localhost:8000/metrics --json
vllm-automantis run --metrics-url http://localhost:8000/metrics --state-file ./automantis-state.json -- python worker.py
```

`monitor` prints running/waiting requests when the vLLM exporter exposes them, plus the throughput, KV cache, preemption delta, and recommended target. `--json` emits one JSON object per poll. `run` starts the command and atomically updates the JSON state file every poll interval. It also sets `VLLM_AUTOMANTIS_STATE_FILE` in the worker's environment. The worker can read the current `target_concurrency` from that file without importing this package:

```python
import json, os
with open(os.environ["VLLM_AUTOMANTIS_STATE_FILE"], encoding="utf-8") as state_file:
    target_concurrency = json.load(state_file)["target_concurrency"]
```

For request-by-request safety, call `RequestAdmissionGate.wait_until_open()` immediately before every POST to vLLM. It rereads the live metrics and target and waits unless running requests are below target, waiting is zero, and KV use is below 82%. Calls in one process are spaced by at least one second so a single scrape cannot authorize a burst. Existing requests are allowed to finish.

```python
import os
from vllm_automantis import RequestAdmissionGate

admission = RequestAdmissionGate(
    state_file=os.environ["VLLM_AUTOMANTIS_STATE_FILE"],
    metrics_url="http://127.0.0.1:8000/metrics",
    kv_cache_limit=0.82,
)

def request_vllm(request):
    admission.wait_until_open()  # before every new HTTP request
    return send_request(request)
```

Both CLI modes accept `--interval` (seconds); `run` also accepts `--verbose` to print recommendations while the worker runs. Both modes default to `max_concurrency=42`; pass `--max-concurrency N` to override. For the current RunPod workload, start with `--max-concurrency 36`. `--aggressive` keeps the same safety guards and ceiling, with faster recovery only while cache is below 75%. The controller holds from 75% to 85%, cuts by four jobs at 85%, and at 92%, a new preemption, or a newly non-empty queue cuts the target to 75% and pauses scale-up for 25 seconds. A non-empty queue always blocks increases. Below 65% cache, eligible increases are two jobs; from 65% to below 75%, they are one job. Apply `RequestAdmissionGate` before each HTTP call to prevent a worker-side burst from filling vLLM's internal waiting queue.

### MCP server

Install the MCP extra from PyPI:

```console
python -m pip install "vllm-automantis[mcp]"
```

For a local checkout or development, use either `python -m pip install ".[mcp]"` or `python -m pip install -e ".[mcp]"`. The MCP extra can also be installed directly from GitHub:

```console
python -m pip install "vllm-automantis[mcp] @ git+https://github.com/CrypticRiji/vllm-automantis.git"
```

Then launch its stdio server:

```console
vllm-automantis-mcp
```

The server exposes `poll_vllm_metrics`, `get_concurrency_recommendation`, and `reset_calibration`. Set `VLLM_METRICS_URL` to change the default endpoint. Configure MCP clients (Codex, Copilot, Claude, Cursor, and others) to launch `vllm-automantis-mcp` as a stdio server.

### Configuration

The class accepts matching keyword arguments, so applications can load environment variables using their preferred configuration library:

| Setting | Default | Meaning |
| --- | --- | --- |
| `MIN_CONCURRENCY` | `1` | Lowest target |
| `MAX_CONCURRENCY` | `42` | Highest target; CLI `--max-concurrency` overrides |
| `INITIAL_CONCURRENCY` | `4` | Starting target |
| `KV_HIGH` | `0.85` | Begin pressure throttling at or above this cache fraction |
| `KV_LOW` | `0.75` | Scale up only below this cache fraction and with no waiting requests |
| `GEN_TOK_HIGH` | unset | Optional fixed throughput throttle threshold |
| `GEN_TOK_LOW` | unset | Optional fixed throughput scale-up threshold; set together with high |
| `COOLDOWN_S` | `12` | Minimum time between target changes |
| `POLL_INTERVAL_S` | `7` in example | Metrics polling cadence |

When both generation thresholds are set (for example `490` and `430` on the A100-SMX pipeline), fixed limits are used. When neither is set, the stable peak is learned and thresholds are derived at 90% high and 78% low.

## Assets

Static version: [automantis.jpeg](assets/automantis.jpeg).

## License

MIT. Built from operational experience in the AdamantisOS i18n pipeline. [adamantis.earth](https://adamantis.earth)
