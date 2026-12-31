import os
import signal

import pytest
from ugbio_cnv.worker_pool import map_in_processes


def _square(x):
    return x * x


def _killed_on_two(x):
    if x == 2:
        os.kill(os.getpid(), signal.SIGKILL)  # what the kernel does to a process when out of memory
    return x


def _raise_on_two(x):
    if x == 2:
        raise ValueError("bad job")
    return x


def test_results_keep_the_job_order():
    assert map_in_processes(_square, range(20), 4) == [x * x for x in range(20)]
    assert map_in_processes(_square, [], 4) == []


def test_killed_worker_raises_instead_of_hanging():
    with pytest.raises(RuntimeError, match="_killed_on_two was killed, most likely out of memory"):
        map_in_processes(_killed_on_two, range(8), 2)


def test_job_exception_is_reraised():
    with pytest.raises(ValueError, match="bad job"):
        map_in_processes(_raise_on_two, range(8), 2)
