"""Optional wall-clock instrumentation for one independent planning call."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

import torch

_active = ContextVar('planner_stage_timing', default=None)


@contextmanager
def collect_stages(device):
    times = Counter()
    token = _active.set((device, times))
    try:
        yield times
    finally:
        _active.reset(token)


def stage(name):
    def decorate(fn):
        @wraps(fn)
        def measured(*args, **kwargs):
            active = _active.get()
            if active is None:
                return fn(*args, **kwargs)
            device, times = active
            # Charge nested operations only to their outer stage.
            token = _active.set(None)
            try:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                start = perf_counter()
                result = fn(*args, **kwargs)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                times[name] += (perf_counter() - start) * 1000
                return result
            finally:
                _active.reset(token)
        return measured
    return decorate
