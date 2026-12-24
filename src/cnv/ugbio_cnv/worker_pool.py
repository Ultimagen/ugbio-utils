"""Run jobs in worker processes, failing (not hanging) when a worker is killed."""

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any


def map_in_processes(func: Callable[[Any], Any], jobs: Iterable[Any], processes: int) -> list[Any]:
    """
    Results of func(job) for each job, in the order of the jobs, computed in up to `processes` worker processes.

    multiprocessing.Pool replaces a worker that was killed (e.g. by the kernel, out of memory) but never reruns or fails
    its job, so Pool.map waits forever. Here a killed worker raises RuntimeError. An exception raised by func is
    re-raised, and the jobs not started yet are cancelled.
    """
    jobs = list(jobs)
    if not jobs:
        return []
    with ProcessPoolExecutor(max_workers=max(1, min(processes, len(jobs)))) as pool:
        try:
            return list(pool.map(func, jobs))
        except BrokenProcessPool as e:
            raise RuntimeError(
                f"A worker process of {getattr(func, '__name__', func)} was killed, most likely out of memory: "
                "use more memory or fewer threads"
            ) from e
