"""Small hysteresis controller driven by vLLM Prometheus metrics.

The controller only recommends a target concurrency. Integrations should stop
dispatching new work above that target and let already active requests finish.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Mapping, Optional
import math
import os
import time

DEFAULT_POLL_INTERVAL_S = 1.0
DEFAULT_KV_PREDICTION_HORIZON_S = 4.0


@dataclass(frozen=True)
class MetricsSample:
    generation_tokens_total: float
    num_preemptions_total: float
    gpu_cache_usage_perc: float


@dataclass(frozen=True)
class ControlDecision:
    changed: bool
    old_target: int
    target: int
    reason: str
    gen_tok_s: Optional[float]
    preemptions_delta: float
    kv_cache: float
    stable_peak_tok_s: Optional[float]
    gen_tok_high: Optional[float]
    gen_tok_low: Optional[float]
    kv_rate: float = 0.0
    kv_projected: float = 0.0
    last_ceiling: Optional[int] = None
    seconds_quiet: float = 0.0

    def format_log(self) -> str:
        rate = "n/a" if self.gen_tok_s is None else f"{self.gen_tok_s:.1f} tok/s"
        return (f"AutoMantis {self.old_target} -> {self.target} ({self.reason}; "
                f"gen={rate}, kv={self.kv_cache:.1%}, "
                f"preemptions_delta={self.preemptions_delta:g}, "
                f"kv_projected={self.kv_projected:.1%}, kv_rate={self.kv_rate:+.3%}/s, "
                f"ceiling={self.last_ceiling}, quiet={self.seconds_quiet:.0f}s)")


def _metric_value(metrics: Mapping[str, float], *names: str) -> float:
    for name in names:
        if name in metrics:
            return float(metrics[name])
    raise KeyError(f"missing metric; expected one of: {', '.join(names)}")


def _normalize_cache(value: float) -> float:
    # vLLM releases/exporters have emitted either a fraction or percent.
    if value > 1.0:
        value /= 100.0
    return min(1.0, max(0.0, value))


def parse_prometheus(text: str) -> dict[str, float]:
    """Parse scalar Prometheus samples, ignoring comments and labeled series.

    For metrics with labels, values are summed (appropriate for the common
    per-engine vLLM counters). Cache usage is averaged across reported series.
    """
    result: dict[str, list[float]] = {}
    wanted = {
        "vllm:generation_tokens_total": "generation_tokens_total",
        "vllm:num_preemptions_total": "num_preemptions_total",
        "vllm:preemptions_total": "num_preemptions_total",
        "vllm:gpu_cache_usage_perc": "gpu_cache_usage_perc",
        "vllm:kv_cache_usage_perc": "gpu_cache_usage_perc",
        "vllm:num_requests_running": "running_requests",
        "vllm:num_requests_waiting": "waiting_requests",
    }
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, raw = line.partition(" ")
        if not sep:
            continue
        canonical = wanted.get(name.split("{", 1)[0])
        if canonical is None:
            continue
        try:
            result.setdefault(canonical, []).append(float(raw.split()[0]))
        except (ValueError, IndexError):
            continue
    parsed: dict[str, float] = {}
    for key, values in result.items():
        parsed[key] = (sum(values) / len(values) if key == "gpu_cache_usage_perc" else sum(values))
    return parsed


class AutoMantisController:
    """Recommend concurrency changes from KV pressure and vLLM counters.

    ``GEN_TOK_HIGH`` and ``GEN_TOK_LOW`` are optional constructor values. Set
    both to use fixed throughput limits; omit both to learn a stable peak and
    derive 90%/78% hysteresis thresholds from it.
    """

    def __init__(self, *, min_concurrency: int = 1, max_concurrency: int = 128,
                 initial_concurrency: int = 4, kv_high: float = 0.85,
                 kv_low: float = 0.75, gen_tok_high: Optional[float] = None,
                 gen_tok_low: Optional[float] = None, cooldown_s: float = 12.0,
                 decrease_fast: int = 4, decrease_slow: int = 2,
                 increase_step: int = 2, learned_high_ratio: float = 0.90,
                 learned_low_ratio: float = 0.78, aggressive: bool = False,
                 stable_low_cache_s: float = 10.0,
                 low_cache_cooldown_s: float = 4.0,
                 aggressive_cooldown_s: float = 5.0,
                 aggressive_low_cache_cooldown_s: float = 2.0,
                 aggressive_kv_high: float = 0.82,
                 emergency_cooldown_s: float = 20.0,
                 pressure_cooldown_s: float = 10.0,
                 recovery_cooldown_s: float = 25.0,
                 kv_prediction_horizon_s: float = DEFAULT_KV_PREDICTION_HORIZON_S,
                 kv_target: float = 0.80,
                 kv_predictive_high: float = 0.83,
                 kv_predictive_stop: float = 0.84,
                 kv_predictive_low: float = 0.77,
                 kv_predictive_very_low: float = 0.70,
                 quiet_probe_after_s: float = 10.0,
                 ceiling_recovery_s: float = 60.0):
        if min_concurrency < 1 or max_concurrency < min_concurrency:
            raise ValueError("concurrency bounds must satisfy 1 <= min <= max")
        if (gen_tok_high is None) != (gen_tok_low is None):
            raise ValueError("set both gen_tok_high and gen_tok_low, or neither")
        if gen_tok_low is not None and gen_tok_high <= gen_tok_low:
            raise ValueError("gen_tok_high must exceed gen_tok_low")
        if not 0 <= kv_low < kv_high <= 1:
            raise ValueError("cache thresholds must satisfy 0 <= low < high <= 1")
        if not kv_low < aggressive_kv_high <= 1:
            raise ValueError("aggressive_kv_high must be above kv_low and at most 1")
        if (kv_prediction_horizon_s <= 0 or not 0 <= kv_predictive_very_low
                < kv_predictive_low <= kv_target <= kv_predictive_high
                < kv_predictive_stop <= 1 or quiet_probe_after_s < 0 or ceiling_recovery_s <= 0):
            raise ValueError("invalid predictive KV horizon or thresholds")
        self.min_concurrency = min_concurrency
        self.max_concurrency = max_concurrency
        self.target_concurrency = min(max(initial_concurrency, min_concurrency), max_concurrency)
        self.kv_high, self.kv_low = kv_high, kv_low
        self.gen_tok_high, self.gen_tok_low = gen_tok_high, gen_tok_low
        self.cooldown_s = cooldown_s
        self.decrease_fast, self.decrease_slow = decrease_fast, decrease_slow
        self.increase_step = increase_step
        self.learned_high_ratio, self.learned_low_ratio = learned_high_ratio, learned_low_ratio
        self.aggressive = aggressive
        self.stable_low_cache_s = stable_low_cache_s
        self.low_cache_cooldown_s = low_cache_cooldown_s
        self.aggressive_cooldown_s = aggressive_cooldown_s
        self.aggressive_low_cache_cooldown_s = aggressive_low_cache_cooldown_s
        self.aggressive_kv_high = aggressive_kv_high
        self.emergency_cooldown_s = emergency_cooldown_s
        self.pressure_cooldown_s = pressure_cooldown_s
        self.recovery_cooldown_s = recovery_cooldown_s
        self.kv_prediction_horizon_s = kv_prediction_horizon_s
        self.kv_target = kv_target
        self.kv_predictive_high = kv_predictive_high
        self.kv_predictive_stop = kv_predictive_stop
        self.kv_predictive_low = kv_predictive_low
        self.kv_predictive_very_low = kv_predictive_very_low
        self.quiet_probe_after_s = quiet_probe_after_s
        self.ceiling_recovery_s = ceiling_recovery_s
        self.stable_peak_tok_s: Optional[float] = None
        self._last_tokens: Optional[float] = None
        self._last_preemptions: Optional[float] = None
        self._last_time: Optional[float] = None
        self._last_change_at = float("-inf")
        self._pending_fast_reason: Optional[str] = None
        self._below_70_since: Optional[float] = None
        self._last_emergency_at = float("-inf")
        self._last_pressure_at = float("-inf")
        self._recovery_until = float("-inf")
        self._was_waiting = False
        self._kv_samples: deque[tuple[float, float]] = deque(maxlen=3)
        self._prediction_active = False
        self._quiet_since: Optional[float] = None
        self._last_ceiling: Optional[int] = None
        self._last_ceiling_raise_at = float("-inf")
        self._last_probe_at = float("-inf")
        self._probe_rate: Optional[float] = None

    @classmethod
    def from_env(cls, *, prefix: str = "", aggressive: bool = False,
                 max_concurrency: Optional[int] = None) -> "AutoMantisController":
        """Build from common environment variables (all values are optional)."""
        def value(name: str, default: str) -> str:
            return os.getenv(prefix + name, default)

        def optional_float(name: str) -> Optional[float]:
            raw = os.getenv(prefix + name)
            return None if raw is None or not raw.strip() else float(raw)

        return cls(
            min_concurrency=int(value("MIN_CONCURRENCY", "1")),
            max_concurrency=(max_concurrency if max_concurrency is not None else
                             int(value("MAX_CONCURRENCY", "128"))),
            initial_concurrency=int(value("INITIAL_CONCURRENCY", "4")),
            kv_high=float(value("KV_HIGH", "0.85")),
            kv_low=float(value("KV_LOW", "0.75")),
            gen_tok_high=optional_float("GEN_TOK_HIGH"),
            gen_tok_low=optional_float("GEN_TOK_LOW"),
            cooldown_s=float(value("COOLDOWN_S", "12")),
            aggressive=aggressive,
            aggressive_kv_high=float(value("AGGRESSIVE_KV_HIGH", "0.82")),
            emergency_cooldown_s=float(value("EMERGENCY_COOLDOWN_S", "20")),
            pressure_cooldown_s=float(value("PRESSURE_COOLDOWN_S", "10")),
            recovery_cooldown_s=float(value("RECOVERY_COOLDOWN_S", "25")),
            kv_prediction_horizon_s=float(value("KV_PREDICTION_HORIZON_S", str(DEFAULT_KV_PREDICTION_HORIZON_S))),
            kv_target=float(value("KV_TARGET", "0.80")),
            kv_predictive_high=float(value("KV_PREDICTIVE_HIGH", "0.83")),
            kv_predictive_stop=float(value("KV_PREDICTIVE_STOP", "0.84")),
            kv_predictive_low=float(value("KV_PREDICTIVE_LOW", "0.77")),
            kv_predictive_very_low=float(value("KV_PREDICTIVE_VERY_LOW", "0.70")),
            quiet_probe_after_s=float(value("QUIET_PROBE_AFTER_S", "10")),
            ceiling_recovery_s=float(value("CEILING_RECOVERY_S", "60")),
        )

    def reset_calibration(self) -> None:
        """Clear metric history and learned throughput while keeping the target."""
        self.stable_peak_tok_s = None
        self._last_tokens = None
        self._last_preemptions = None
        self._last_time = None
        self._last_change_at = float("-inf")
        self._pending_fast_reason = None
        self._below_70_since = None
        self._last_emergency_at = float("-inf")
        self._last_pressure_at = float("-inf")
        self._recovery_until = float("-inf")
        self._was_waiting = False
        self._kv_samples.clear()
        self._prediction_active = False
        self._quiet_since = None
        self._last_ceiling = None
        self._last_ceiling_raise_at = float("-inf")
        self._last_probe_at = float("-inf")
        self._probe_rate = None

    def update_metrics(self, metrics: Mapping[str, float], *, now: Optional[float] = None) -> ControlDecision:
        """Consume a parsed metric mapping and return the current decision."""
        timestamp = time.monotonic() if now is None else now
        tokens = _metric_value(metrics, "generation_tokens_total", "vllm:generation_tokens_total")
        preemptions = _metric_value(metrics, "num_preemptions_total", "vllm:num_preemptions_total", "vllm:preemptions_total")
        cache = _normalize_cache(_metric_value(metrics, "gpu_cache_usage_perc", "kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"))
        waiting = max(0.0, float(metrics.get("waiting_requests", 0.0)))
        self._kv_samples.append((timestamp, cache))
        kv_rate = 0.0
        if len(self._kv_samples) >= 2:
            kv_prev_time, kv_prev = self._kv_samples[0]
            kv_dt = timestamp - kv_prev_time
            if kv_dt > 0:
                kv_rate = (cache - kv_prev) / kv_dt
        kv_projected = cache + kv_rate * self.kv_prediction_horizon_s
        self._last_kv, self._last_kv_time = cache, timestamp
        if kv_projected <= self.kv_predictive_high:
            self._prediction_active = False
        gen_rate: Optional[float] = None
        preempt_delta = 0.0
        has_previous_sample = self._last_time is not None and timestamp > self._last_time
        if has_previous_sample:
            elapsed = timestamp - self._last_time
            gen_rate = max(0.0, tokens - (self._last_tokens or 0.0)) / elapsed
            preempt_delta = max(0.0, preemptions - (self._last_preemptions or 0.0))
        self._last_tokens, self._last_preemptions, self._last_time = tokens, preemptions, timestamp
        if cache < 0.70:
            if self._below_70_since is None:
                self._below_70_since = timestamp
        else:
            self._below_70_since = None

        if gen_rate is not None and preempt_delta == 0 and cache < self.kv_high:
            if self.stable_peak_tok_s is None or gen_rate > self.stable_peak_tok_s:
                self.stable_peak_tok_s = gen_rate
        high, low = self._thresholds()
        old = self.target_concurrency
        reason = "hold"
        if waiting > 0 or preempt_delta > 0:
            self._quiet_since = timestamp
        elif self._quiet_since is None:
            self._quiet_since = timestamp
        seconds_quiet = max(0.0, timestamp - self._quiet_since)
        if (self._last_ceiling is not None and seconds_quiet >= self.ceiling_recovery_s
                and timestamp - self._last_ceiling_raise_at >= self.ceiling_recovery_s):
            self._last_ceiling += 1
            self._last_ceiling_raise_at = timestamp

        probe_rate_increased = (
            self._probe_rate is not None and kv_rate > self._probe_rate + 1e-6
        )
        if self._probe_rate is not None:
            self._probe_rate = None
        emergency = waiting > 0 or preempt_delta > 0
        emergency_reason = "preemptions" if preempt_delta > 0 else "queue_waiting"
        # A waiting queue is an episode: cut once on entry, then keep the
        # queue lock engaged. Fresh preemption deltas always apply immediately.
        emergency_due = (
            preempt_delta > 0
            or (waiting > 0 and not self._was_waiting)
        )
        if emergency and emergency_due and (
                preempt_delta > 0 or timestamp - self._last_emergency_at >= self.emergency_cooldown_s):
            reason = emergency_reason
            self.target_concurrency = max(
                self.min_concurrency, 8, int(self.target_concurrency * 0.85)
            )
            self._last_ceiling = max(8, self.target_concurrency - 2)
            self._last_ceiling_raise_at = timestamp
            self._last_emergency_at = timestamp
            self._recovery_until = timestamp + self.recovery_cooldown_s
        elif kv_projected > self.kv_predictive_stop and not self._prediction_active:
            reason = "kv_predictive_high"
            decrease = 4 if kv_rate > 0.01 else 3 if kv_rate > 0.005 else 2
            self.target_concurrency -= decrease
            self._last_ceiling = max(8, self.target_concurrency - 2)
            self._last_ceiling_raise_at = timestamp
            self._prediction_active = True
            self._recovery_until = timestamp + self.recovery_cooldown_s
            self._last_pressure_at = timestamp
            self._quiet_since = timestamp
            seconds_quiet = 0.0
        elif kv_projected > self.kv_predictive_stop:
            reason = "kv_predictive_hold"
        elif probe_rate_increased:
            reason = "probe_reverted"
            self.target_concurrency -= 1
            self._last_ceiling = max(8, self.target_concurrency - 2)
            self._last_ceiling_raise_at = timestamp
            self._quiet_since = timestamp
            seconds_quiet = 0.0
        elif kv_projected < self.kv_predictive_low:
            if waiting == 0 and preempt_delta == 0 and has_previous_sample and timestamp >= self._recovery_until:
                headroom = self.kv_target - kv_projected
                step = 4 if headroom > 0.10 else 2 if headroom > 0.04 else 1
                if self._last_ceiling is not None:
                    fast_limit = max(8, self._last_ceiling - 2)
                    if self.target_concurrency >= fast_limit:
                        step = 1
                    else:
                        step = min(step, fast_limit - self.target_concurrency)
                if step and timestamp - self._last_change_at >= self.cooldown_s:
                    reason = "kv_headroom_up"
                    self.target_concurrency += step
        elif self.kv_predictive_low <= kv_projected <= self.kv_predictive_high:
            if (waiting == 0 and preempt_delta == 0 and seconds_quiet >= self.quiet_probe_after_s
                    and kv_rate <= 0.005 and timestamp - self._last_probe_at >= self.quiet_probe_after_s
                    and self._prediction_active is False):
                probe_limit = self.max_concurrency
                if self._last_ceiling is not None:
                    probe_limit = min(probe_limit, self._last_ceiling + 1)
                if self.target_concurrency < probe_limit and timestamp >= self._recovery_until:
                    reason = "micro_probe"
                    self.target_concurrency += 1
                    self._probe_rate = kv_rate
                    self._last_probe_at = timestamp
            else:
                reason = "kv_target_band"
        else:
            reason = "kv_transition_band"

        self._was_waiting = waiting > 0

        self.target_concurrency = min(self.max_concurrency, max(self.min_concurrency, self.target_concurrency))
        changed = self.target_concurrency != old
        if changed:
            self._last_change_at = timestamp
        else:
            reason = "hold"
        return ControlDecision(changed, old, self.target_concurrency, reason, gen_rate,
                               preempt_delta, cache, self.stable_peak_tok_s, high, low,
                               kv_rate, kv_projected, self._last_ceiling, seconds_quiet)

    def _thresholds(self) -> tuple[Optional[float], Optional[float]]:
        if self.gen_tok_high is not None:
            return self.gen_tok_high, self.gen_tok_low
        if self.stable_peak_tok_s is None or not math.isfinite(self.stable_peak_tok_s):
            return None, None
        return (self.stable_peak_tok_s * self.learned_high_ratio,
                self.stable_peak_tok_s * self.learned_low_ratio)
