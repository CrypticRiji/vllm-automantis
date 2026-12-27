"""Runnable demonstration: python examples/basic_async_worker.py

Set VLLM_METRICS_URL when the vLLM metrics endpoint is not localhost:8000.
The demo generates jobs locally; replace process_job with your vLLM call.
"""

import asyncio
import os
import urllib.request

from vllm_automantis import AutoMantisController, parse_prometheus

METRICS_URL = os.getenv("VLLM_METRICS_URL", "http://127.0.0.1:8000/metrics")
POLL_INTERVAL_S = float(os.getenv("POLL_INTERVAL_S", "7"))


async def fetch_metrics():
    def get():
        with urllib.request.urlopen(METRICS_URL, timeout=5) as response:
            return parse_prometheus(response.read().decode("utf-8"))
    return await asyncio.to_thread(get)


async def process_job(job_id):
    """Replace with one call to your vLLM-backed worker operation."""
    await asyncio.sleep(0.5)
    print(f"finished job {job_id}")


async def run_worker():
    controller = AutoMantisController.from_env()
    # Reserve the configured maximum; changing the target only gates admission
    # of new jobs, so in-flight work is never cancelled when the target drops.
    max_slots = controller.max_concurrency
    slots = asyncio.Semaphore(max_slots)
    active = 0
    wake = asyncio.Condition()

    async def tracked_job(job_id):
        nonlocal active
        async with slots:
            async with wake:
                await wake.wait_for(lambda: active < controller.target_concurrency)
                active += 1
            try:
                await process_job(job_id)
            finally:
                async with wake:
                    active -= 1
                    wake.notify_all()

    async def monitor():
        while True:
            try:
                decision = controller.update_metrics(await fetch_metrics())
                if decision.changed:
                    print(decision.format_log(), flush=True)
                    async with wake:
                        wake.notify_all()
            except Exception as exc:
                print(f"metrics unavailable ({exc}); keeping current target", flush=True)
            await asyncio.sleep(POLL_INTERVAL_S)

    monitor_task = asyncio.create_task(monitor())
    try:
        # A finite stream keeps this example directly runnable. Replace with
        # your own queue/producer; the target gates admission in tracked_job.
        for batch_start in range(0, 1000, max_slots):
            await asyncio.gather(*(tracked_job(i) for i in range(batch_start, batch_start + max_slots)))
    finally:
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(run_worker())
