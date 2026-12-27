"""Client-side admission gate for workers using a vLLM metrics endpoint.

Each call to :meth:`RequestAdmissionGate.wait_until_open` waits until the
worker's current target and live vLLM metrics permit one more request. Calls
from a single process are spaced so concurrent workers cannot all reuse one
stale scrape and burst into vLLM together.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
from typing import Optional
from urllib.request import urlopen

from .controller import parse_prometheus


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
                 poll_interval_s: float = 0.5,
                 min_start_interval_s: float = 1.0,
                 request_timeout_s: float = 5.0):
        if not 0 < kv_cache_limit <= 1:
            raise ValueError("kv_cache_limit must be in (0, 1]")
        if poll_interval_s <= 0 or min_start_interval_s < 0 or request_timeout_s <= 0:
            raise ValueError("poll and timeout values must be positive")
        self.state_file = Path(state_file)
        self.metrics_url = metrics_url
        self.kv_cache_limit = kv_cache_limit
        self.poll_interval_s = poll_interval_s
        self.min_start_interval_s = min_start_interval_s
        self.request_timeout_s = request_timeout_s
        self._lock = threading.Lock()
        self._last_admission = float("-inf")

    def _target(self) -> Optional[int]:
        try:
            payload = json.loads(self.state_file.read_text(encoding="utf-8"))
            target = payload.get("target_concurrency")
            return target if isinstance(target, int) and target > 0 else None
        except (OSError, ValueError, TypeError):
            return None

    def _metrics(self) -> dict[str, float]:
        with urlopen(self.metrics_url, timeout=self.request_timeout_s) as response:
            return parse_prometheus(response.read().decode("utf-8", "replace"))

    def wait_until_open(self) -> None:
        """Return only when one new request is safe to dispatch."""
        with self._lock:
            while True:
                try:
                    target = self._target()
                    metrics = self._metrics()
                    running = metrics.get("running_requests")
                    waiting = metrics.get("waiting_requests")
                    cache = metrics.get("gpu_cache_usage_perc")
                    now = time.monotonic()
                    if (target is not None and running is not None and waiting is not None
                            and cache is not None and math.isfinite(running)
                            and math.isfinite(waiting) and math.isfinite(cache)
                            and running < target and waiting == 0
                            and cache < self.kv_cache_limit
                            and now - self._last_admission >= self.min_start_interval_s):
                        self._last_admission = now
                        return
                except Exception:
                    # Metrics or state may be briefly unavailable during startup.
                    pass
                time.sleep(self.poll_interval_s)
