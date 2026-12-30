from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import threading
import time

import numpy as np


def loaded(exe, env):
    threads = 8
    ready = threading.Barrier(threads + 1)
    stop = threading.Event()
    size = 256 << 20

    def copy():
        a = np.ones(size, np.uint8)
        b = np.empty_like(a)
        np.copyto(b, a)
        ready.wait(timeout=20)
        spans = [time.perf_counter()]
        while not stop.is_set():
            np.copyto(b, a)
            spans.append(time.perf_counter())
        return spans

    with ThreadPoolExecutor(max_workers=threads) as pool:
        tasks = [pool.submit(copy) for _ in range(threads)]
        try:
            ready.wait(timeout=20)
            time.sleep(1)
            print(f"{threads} CPU copy threads, {size >> 20} MiB each way per copy", flush=True)
            start = time.perf_counter()
            result = subprocess.run([exe], env=env, stdout=sys.stdout, stderr=subprocess.STDOUT, timeout=40)
            end = time.perf_counter()
        finally:
            stop.set()
    count = 0
    for task in tasks:
        ticks = task.result()
        count += sum(max(0., min(b, end) - max(a, start)) / (b - a) for a, b in zip(ticks, ticks[1:]))
    print(f"CPU copies {2 * size * count / (end - start) / 1e9:.2f} GB/s over {end - start:.3f} s", flush=True)
    return result.returncode == 0
