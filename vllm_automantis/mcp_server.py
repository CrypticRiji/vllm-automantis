"""Optional stdio MCP server exposing the AutoMantis controller."""

from __future__ import annotations

import os
from urllib.request import urlopen

from . import AutoMantisController, parse_prometheus

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover - depends on the optional extra
    raise SystemExit('MCP support needs the optional dependency: pip install "vllm-automantis[mcp]"') from exc


DEFAULT_METRICS_URL = os.getenv("VLLM_METRICS_URL", "http://localhost:8000/metrics")
controller = AutoMantisController.from_env()
last_recommendation: dict[str, object] = {
    "target_concurrency": controller.target_concurrency,
    "status": "not_polled",
}
server = FastMCP("vllm-automantis")


@server.tool()
def poll_vllm_metrics(metrics_url: str = DEFAULT_METRICS_URL) -> dict[str, object]:
    """Fetch vLLM Prometheus metrics and update the concurrency recommendation."""
    global last_recommendation
    with urlopen(metrics_url, timeout=5) as response:
        metrics = parse_prometheus(response.read().decode("utf-8"))
    decision = controller.update_metrics(metrics)
    last_recommendation = {
        "status": "ok",
        "metrics_url": metrics_url,
        "running_requests": metrics.get("running_requests"),
        "waiting_requests": metrics.get("waiting_requests"),
        "target_concurrency": decision.target,
        "previous_target": decision.old_target,
        "changed": decision.changed,
        "reason": decision.reason,
        "gen_tok_s": decision.gen_tok_s,
        "preemptions_delta": decision.preemptions_delta,
        "kv_cache": decision.kv_cache,
        "stable_peak_tok_s": decision.stable_peak_tok_s,
        "gen_tok_high": decision.gen_tok_high,
        "gen_tok_low": decision.gen_tok_low,
    }
    return last_recommendation


@server.tool()
def get_concurrency_recommendation() -> dict[str, object]:
    """Return the latest recommendation, or the initial target before first poll."""
    return last_recommendation


@server.tool()
def reset_calibration() -> dict[str, object]:
    """Clear counter history and learned throughput peak, preserving current target."""
    global last_recommendation
    controller.reset_calibration()
    last_recommendation = {
        "status": "reset",
        "target_concurrency": controller.target_concurrency,
    }
    return last_recommendation


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
