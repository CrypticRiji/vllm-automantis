"""Command-line monitor and state-file runner for vLLM workers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from . import AutoMantisController, parse_prometheus
from .controller import DEFAULT_POLL_INTERVAL_S


def _read_metrics(url: str) -> dict[str, float]:
    with urlopen(url, timeout=5) as response:
        return parse_prometheus(response.read().decode("utf-8"))


def _sample(controller: AutoMantisController, url: str) -> dict[str, object]:
    metrics = _read_metrics(url)
    decision = controller.update_metrics(metrics)
    return {
        "timestamp": time.time(),
        "running_requests": metrics.get("running_requests"),
        "waiting_requests": metrics.get("waiting_requests"),
        "target_concurrency": decision.target,
        "previous_target": decision.old_target,
        "changed": decision.changed,
        "reason": decision.reason,
        "gen_tok_s": decision.gen_tok_s,
        "preemptions_delta": decision.preemptions_delta,
        "kv_cache": decision.kv_cache,
        "kv_rate": decision.kv_rate,
        "kv_projected": decision.kv_projected,
        "last_ceiling": decision.last_ceiling,
        "seconds_quiet": decision.seconds_quiet,
        "stable_peak_tok_s": decision.stable_peak_tok_s,
        "gen_tok_high": decision.gen_tok_high,
        "gen_tok_low": decision.gen_tok_low,
    }


def _write_state(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _print_sample(payload: dict[str, object], *, json_mode: bool) -> None:
    if json_mode:
        print(json.dumps(payload, separators=(",", ":")), flush=True)
        return
    rate = payload.get("gen_tok_s")
    rate_text = "n/a" if rate is None else f"{float(rate):.1f} tok/s"
    running = payload.get("running_requests")
    waiting = payload.get("waiting_requests")
    requests_text = "n/a" if running is None or waiting is None else f"{running:g}/{waiting:g}"
    print(
        f"running/waiting={requests_text} | target={payload['target_concurrency']} | gen={rate_text} | "
        f"KV={float(payload['kv_cache']):.1%} ({float(payload['kv_rate']):+.3%}/s) | "
        f"KV→={float(payload['kv_projected']):.1%} | "
        f"preemptionsΔ={payload['preemptions_delta']} | {payload['reason']}",
        flush=True,
    )


def _monitor(args: argparse.Namespace) -> int:
    controller = AutoMantisController.from_env(aggressive=args.aggressive, max_concurrency=args.max_concurrency)
    while True:
        try:
            _print_sample(_sample(controller, args.metrics_url), json_mode=args.json)
        except Exception as exc:
            if args.json:
                print(json.dumps({"error": str(exc), "target_concurrency": controller.target_concurrency}), flush=True)
            else:
                print(f"metrics error: {exc}; target={controller.target_concurrency}", file=sys.stderr, flush=True)
        time.sleep(args.interval)


def _run(args: argparse.Namespace) -> int:
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("run requires a command after --, e.g. vllm-automantis run --metrics-url URL -- python worker.py")

    controller = AutoMantisController.from_env(aggressive=args.aggressive, max_concurrency=args.max_concurrency)
    state_file = Path(args.state_file).expanduser().resolve()
    child_env = os.environ.copy()
    child_env["VLLM_AUTOMANTIS_STATE_FILE"] = str(state_file)
    _write_state(state_file, {
        "target_concurrency": controller.target_concurrency,
        "status": "starting",
        "metrics_url": args.metrics_url,
    })
    child = subprocess.Popen(command, env=child_env)
    try:
        while child.poll() is None:
            try:
                payload = _sample(controller, args.metrics_url)
                payload["status"] = "running"
                payload["metrics_url"] = args.metrics_url
                _write_state(state_file, payload)
                if args.verbose:
                    _print_sample(payload, json_mode=False)
            except Exception as exc:
                previous = {}
                try:
                    previous = json.loads(state_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    previous = {"target_concurrency": controller.target_concurrency}
                previous.update({"status": "metrics_error", "error": str(exc), "metrics_url": args.metrics_url})
                _write_state(state_file, previous)
                if args.verbose:
                    print(f"metrics error: {exc}; target={controller.target_concurrency}", file=sys.stderr, flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        return 130
    finally:
        if child.poll() is None:
            child.terminate()
    return child.wait()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vllm-automantis", description="Adaptive vLLM worker concurrency")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    monitor = subparsers.add_parser("monitor", help="print live metrics and recommended concurrency")
    monitor.add_argument("--metrics-url", default="http://localhost:8000/metrics")
    monitor.add_argument("--poll-interval", "--interval", dest="interval", type=float,
                         default=float(os.getenv("POLL_INTERVAL_S", str(DEFAULT_POLL_INTERVAL_S))),
                         help="metrics polling interval in seconds (default: 1.0)")
    monitor.add_argument("--json", action="store_true", help="emit one JSON object per poll")
    monitor_profile = monitor.add_mutually_exclusive_group()
    monitor_profile.add_argument("--aggressive", dest="aggressive", action="store_true",
                                 help="use the default fast scale-up profile")
    monitor_profile.add_argument("--conservative", dest="aggressive", action="store_false",
                                 help="start at 4 and wait longer between scale-up steps")
    monitor.set_defaults(aggressive=True)
    monitor.add_argument("--max-concurrency", type=int, default=None,
                         help="optional explicit concurrency ceiling (default: no ceiling)")
    monitor.set_defaults(handler=_monitor)

    run = subparsers.add_parser("run", help="run a worker and publish a live JSON state file")
    run.add_argument("--metrics-url", default="http://localhost:8000/metrics")
    run.add_argument("--poll-interval", "--interval", dest="interval", type=float,
                     default=float(os.getenv("POLL_INTERVAL_S", str(DEFAULT_POLL_INTERVAL_S))),
                     help="metrics polling interval in seconds (default: 1.0)")
    run.add_argument("--state-file", default="vllm-automantis-state.json", help="JSON path readable by the worker")
    run.add_argument("--verbose", action="store_true", help="also print recommendations to the terminal")
    run_profile = run.add_mutually_exclusive_group()
    run_profile.add_argument("--aggressive", dest="aggressive", action="store_true",
                             help="use the default fast scale-up profile")
    run_profile.add_argument("--conservative", dest="aggressive", action="store_false",
                             help="start at 4 and wait longer between scale-up steps")
    run.set_defaults(aggressive=True)
    run.add_argument("--max-concurrency", type=int, default=None,
                     help="optional explicit concurrency ceiling (default: no ceiling)")
    run.add_argument("command", nargs=argparse.REMAINDER, help="worker command after --")
    run.set_defaults(handler=_run)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if getattr(args, "interval", 1) <= 0:
        raise SystemExit("--interval must be greater than zero")
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
