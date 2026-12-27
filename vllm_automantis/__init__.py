"""Hardware-agnostic concurrency control for vLLM workers."""

from .controller import AutoMantisController, ControlDecision, MetricsSample, parse_prometheus
from .admission import RequestAdmissionGate

__all__ = ["AutoMantisController", "ControlDecision", "MetricsSample", "RequestAdmissionGate", "parse_prometheus"]
__version__ = "0.1.0"
