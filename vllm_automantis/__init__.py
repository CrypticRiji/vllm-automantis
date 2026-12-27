"""Hardware-agnostic concurrency control for vLLM workers."""

from .controller import AutoMantisController, ControlDecision, MetricsSample, parse_prometheus

__all__ = ["AutoMantisController", "ControlDecision", "MetricsSample", "parse_prometheus"]
__version__ = "0.1.0"
