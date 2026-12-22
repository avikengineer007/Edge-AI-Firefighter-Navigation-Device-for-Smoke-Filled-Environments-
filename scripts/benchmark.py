"""Benchmark script: measures boot-to-ready time, p95 latency, and throughput."""

from __future__ import annotations

import time
import numpy as np
from ffnav.app import FirefighterNavApp
from ffnav.config import load_config


def main() -> None:
    t_boot0 = time.perf_counter()
    cfg = load_config("configs/default.yaml")
    app = FirefighterNavApp(cfg)
    app.start()
    boot_s = time.perf_counter() - t_boot0

    latencies_ms: list[float] = []
    n_frames = 100
    t_run0 = time.perf_counter()
    for _ in range(n_frames):
        _, lat_ms, _ = app.step(render=False)
        latencies_ms.append(lat_ms)
    total_s = time.perf_counter() - t_run0
    app.stop()

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    fps = n_frames / total_s

    print(f"Boot-to-ready : {boot_s:.3f} s (target < 30.0 s)")
    print(f"Latency p50   : {p50:.2f} ms")
    print(f"Latency p95   : {p95:.2f} ms (target < 250.0 ms)")
    print(f"Throughput    : {fps:.1f} FPS (thermal target ~8.7 FPS)")


if __name__ == "__main__":
    main()
