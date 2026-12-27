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

- **Predictive throttle (`-2` to `-4` jobs):** when the four-second KV projection exceeds 84%, close request admission and reduce more when KV is rising faster
- **Emergency throttle:** on a new waiting queue or any new preemption, cut the target to 85% (minimum 8), record a ceiling, and pause recovery for 25 seconds
- **Predictive scale-up (`+4` / `+2` / `+1` jobs):** when projected KV headroom is above 10% / 4%, with an empty queue and no new preemptions
- **Micro-probe (`+1` job):** after 10 quiet seconds in the 77–83% band when KV slope is at most 0.005/s; revert the slot if the slope rises
- **Deadband (hold):** keep concurrency steady around the 80% target so the controller doesn't oscillate

Generation throughput and optional learned thresholds remain available in the decision metadata. Admission and concurrency changes use the projected KV band and preemption/queue signals. No external API or runtime dependency is required; the controller is a small CPU-side loop beside vLLM.

## Real-World Snapshot (AdamantisOS i18n Pipeline)

Empirical A100-SMX preset and observations from a live translation batch (these values are an example, not defaults for other GPUs):

| Setting / observation | Value |
| --- | --- |
| Preset concurrency bounds | `min=12`, `max=42` |
| Throughput high / low | `490 / 430 tok/s` |
| Predicted KV target band | `77–83%` |
| Observed pressure point | Around `500 generation tok/s`; long documents raised KV use and preemptions sooner than short chunks |

## Quickstart

Install from PyPI with `python -m pip install "vllm-automantis"`, then use the controller to adjust how many new jobs are dispatched. For local development, use `python -m pip install -e .`; direct GitHub installation is also available with `python -m pip install "vllm-automantis @ git+https://github.com/CrypticRiji/vllm-automantis.git"`. Already active requests should be allowed to finish when the target decreases.

```python
from vllm_automantis import AutoMantisController

controller = AutoMantisController()  # generic defaults: start at 4; no fixed upper ceiling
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

For request-by-request safety, call `RequestAdmissionGate.wait_until_open()` immediately before every POST to vLLM. It rereads the live metrics and target and waits unless running requests are below target, waiting is zero, current KV use is below 82%, and the four-second KV projection is at most 84%. Calls in one process are spaced by at least one second so a single scrape cannot authorize a burst. Existing requests are allowed to finish.

```python
import os
from vllm_automantis import RequestAdmissionGate

admission = RequestAdmissionGate(
    state_file=os.environ["VLLM_AUTOMANTIS_STATE_FILE"],
    metrics_url="http://127.0.0.1:8000/metrics",
    kv_cache_limit=0.82,
    kv_projected_limit=0.84,
    projection_horizon_s=4.0,
)

def request_vllm(request):
    admission.wait_until_open()  # before every new HTTP request
    return send_request(request)
```

Both CLI modes poll every second by default (`--poll-interval`; legacy alias `--interval`). `run` also accepts `--verbose` to print recommendations while the worker runs. There is no default concurrency ceiling; pass `--max-concurrency N` only if you explicitly want one. The KV predictor uses a four-second horizon and a rolling three-sample KV slope by default. When projected KV exceeds 84%, the target drops by two to four slots according to the slope and the client gate closes. The controller holds in the 77–83% target band, uses +4/+2/+1 below it according to headroom, and tries +1 micro-probes in-band after 10 quiet seconds. A new waiting queue or preemption cuts target to 85% of its prior value (minimum 8). Apply `RequestAdmissionGate` before each HTTP call; it also closes on current KV at 82% and projected KV above 84%.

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

The default profile starts at 24 requests, has no fixed concurrency ceiling, and scales up every 2 seconds while projected KV stays below the target band. It still immediately backs off for new preemptions, vLLM waiting requests, or projected KV above 84%. Use `--conservative` to start at 4 and wait 12 seconds between scale-up steps. You can tune either profile further with environment variables.

| Setting | Default | Meaning |
| --- | --- | --- |
| `MIN_CONCURRENCY` | `1` | Lowest target |
| `MAX_CONCURRENCY` | unset | Optional explicit ceiling; unset means no fixed ceiling |
| `INITIAL_CONCURRENCY` | `24` (fast) / `4` (`--conservative`) | Starting target |
| `POLL_INTERVAL_S` | `1.0` | vLLM metrics poll interval in seconds |
| `KV_PREDICTION_HORIZON_S` | `4` | Seconds ahead for the KV projection |
| `KV_TARGET` | `0.80` | Desired KV-cache operating point |
| `KV_PREDICTIVE_HIGH` | `0.83` | Upper edge of the target band |
| `KV_PREDICTIVE_STOP` | `0.84` | Predictive throttle and gate-close threshold |
| `KV_PREDICTIVE_LOW` | `0.77` | Lower edge of the target band |
| `KV_PREDICTIVE_VERY_LOW` | `0.70` | Projected cache below this uses a +4 step |
| `QUIET_PROBE_AFTER_S` | `10` | Minimum quiet interval before an in-band probe |
| `CEILING_RECOVERY_S` | `60` | Quiet interval before raising the learned ceiling by one |
| `KV_HIGH` / `KV_LOW` | legacy values | Retained for compatibility and calibration metadata |
| `GEN_TOK_HIGH` | unset | Optional legacy threshold retained in decision metadata |
| `GEN_TOK_LOW` | unset | Optional legacy threshold retained in decision metadata; set together with high |
| `COOLDOWN_S` | `2` (fast) / `12` (`--conservative`) | Minimum time between scale-up changes |
| `POLL_INTERVAL_S` | `1.0` | Metrics polling cadence |

`GEN_TOK_HIGH` and `GEN_TOK_LOW` remain accepted and reported for compatibility; the predictive KV band controls scale changes.

For example, tune a smaller GPU down without changing code:

```console
INITIAL_CONCURRENCY=8 COOLDOWN_S=10 vllm-automantis run --metrics-url http://localhost:8000/metrics -- python worker.py
```

Or select the slower built-in profile:

```console
vllm-automantis run --conservative --metrics-url http://localhost:8000/metrics -- python worker.py
```

## Assets

Static version: [automantis.jpeg](assets/automantis.jpeg).

## License

MIT. Built from operational experience in the AdamantisOS i18n pipeline. [adamantis.earth](https://adamantis.earth)
