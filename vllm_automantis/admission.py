"""Client-side admission gate for workers using a vLLM metrics endpoint.

Each call to :meth:`RequestAdmissionGate.wait_until_open` waits until the
worker's current target and live vLLM metrics permit one more request. Calls
from a single process are spaced so concurrent workers cannot all reuse one
stale scrape and burst into vLLM together.
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
import threading
import time
from typing import Optional
from urllib.request import urlopen

from .controller import DEFAULT_KV_PREDICTION_HORIZON_S, DEFAULT_POLL_INTERVAL_S, parse_prometheus


class RequestAdmissionGate:
    """Block new HTTP requests until vLLM has measurable capacity.

    The state file must contain ``target_concurrency`` (as written by
    ``vllm-automantis run``). A permit requires all of:

    * ``running_requests < target_concurrency``
    * ``waiting_requests == 0``
    * normalized KV-cache use below ``kv_cache_limit``

    At most one permit is returned per ``min_start_interval_s`` in this
    process. Existing HTTP requests are not interrupted when the gate closes.
    """

    def __init__(self, *, state_file: str | Path,
                 metrics_url: str = "http://localhost:8000/metrics",
                 kv_cache_limit: float = 0.82,
                 kv_projected_limit: float = 0.84,
                 projection_horizon_s: float = DEFAULT_KV_PREDICTION_HORIZON_S,
                 poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
                 min_start_interval_s: float = 1.0,
                 request_timeout_s: float = 5.0):
        if not 0 < kv_cache_limit <= 1 or not 0 < kv_projected_limit <= 1:
            raise ValueError("KV limits must be in (0, 1]")
        if projection_horizon_s <= 0 or poll_interval_s <= 0 or min_start_interval_s < 0 or request_timeout_s <= 0:
            raise ValueError("poll and timeout values must be positive")
        self.state_file = Path(state_file)
        self.metrics_url = metrics_url
        self.kv_cache_limit = kv_cache_limit
        self.kv_projected_limit = kv_projected_limit
        self.projection_horizon_s = projection_horizon_s
        self.poll_interval_s = poll_interval_s
        self.min_start_interval_s = min_start_interval_s
        self.request_timeout_s = request_timeout_s
        self._lock = threading.Lock()
        self._last_admission = float("-inf")
        self._kv_samples: deque[tuple[float, float]] = deque(maxlen=3)

    def _state(self) -> dict[str, object]:
        try:
            payload = json.loads(self.state_file.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _metrics(self) -> dict[str, float]:
        with urlopen(self.metrics_url, timeout=self.request_timeout_s) as response:
            return parse_prometheus(response.read().decode("utf-8", "replace"))

    def wait_until_open(self) -> None:
        """Return only when one new request is safe to dispatch."""
        with self._lock:
            while True:
                try:
                    state = self._state()
                    target = state.get("target_concurrency")
                    metrics = self._metrics()
                    running = metrics.get("running_requests")
                    waiting = metrics.get("waiting_requests")
                    cache = metrics.get("gpu_cache_usage_perc")
                    now = time.monotonic()
                    kv_rate = 0.0
                    if cache is not None:
                        self._kv_samples.append((now, cache))
                        if len(self._kv_samples) >= 2:
                            previous_time, previous_cache = self._kv_samples[0]
                            dt = now - previous_time
                            if dt > 0:
                                kv_rate = (cache - previous_cache) / dt
                    local_projection = (cache + kv_rate * self.projection_horizon_s
                                        if cache is not None else float("inf"))
                    state_projection = state.get("kv_projected")
                    if not isinstance(state_projection, (int, float)) or not math.isfinite(state_projection):
                        state_projection = local_projection
                    kv_projected = max(local_projection, float(state_projection))
                    if (target is not None and running is not None and waiting is not None
                            and cache is not None and math.isfinite(running)
                            and math.isfinite(waiting) and math.isfinite(cache)
                            and isinstance(target, int) and target > 0
                            and running < target and waiting == 0
                            and cache < self.kv_cache_limit
                            and kv_projected <= self.kv_projected_limit
                            and now - self._last_admission >= self.min_start_interval_s):
                        self._last_admission = now
                        return
                except Exception:
                    # Metrics or state may be briefly unavailable during startup.
                    pass
                time.sleep(self.poll_interval_s)
