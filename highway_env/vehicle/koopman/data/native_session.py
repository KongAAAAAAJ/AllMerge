"""Koopman collection: one Chapter 6 VS session per isolated worker.

A separate Chapter 4 process establishes the model's I/O counts and timing.
Do not call vs_read_configuration in the Chapter 6 worker.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import os
from pathlib import Path
import subprocess
import sys

N_IMPORT, N_EXPORT = 3, 19
LIFECYCLE = "chapter6_terminate_free_all_v1"
CONTRACT_PREFIX = "[VS CONTRACT] "


def _bind(dll, name, args, result):
    fn = getattr(dll, name)
    fn.argtypes, fn.restype = args, result
    return fn


def _sim_bytes(path):
    return str(path).encode("mbcs") if os.name == "nt" else os.fsencode(path)


class _API:
    def __init__(self, dll_path):
        self.dll = C.CDLL(str(dll_path))  # SDK __cdecl
        real, integer, charp = C.c_double, C.c_int, C.c_char_p
        rp = C.POINTER(real)
        self.error = _bind(self.dll, "vs_error_occurred", [], integer)
        self.message = _bind(self.dll, "vs_get_error_message", [], charp)
        self.copy = _bind(self.dll, "vs_copy_export_vars", [rp], None)
        self.integrate = _bind(self.dll, "vs_integrate_io", [real, rp, rp], integer)
        self.step = _bind(self.dll, "vs_get_tstep", [], real)

    def check(self):
        if self.error():
            raise RuntimeError(f"VS solver error: {self.message()!r}")


def validate_contract(contract):
    if (contract["n_import"], contract["n_export"]) != (N_IMPORT, N_EXPORT):
        raise ValueError(f"TruckSim requires 3 imports / 19 exports: {contract}")
    t0, stop, dt = (float(contract[k]) for k in ("t_start", "t_stop", "t_step"))
    if not all(map(math.isfinite, (t0, stop, dt))) or dt <= 0:
        raise ValueError(f"Invalid TruckSim timing: {contract}")
    if stop >= 0 and stop < t0 + dt - 1e-9:
        raise ValueError(f"No available solver step: {contract}")
    return dict(n_import=N_IMPORT, n_export=N_EXPORT, t_start=t0, t_stop=stop, t_step=dt)


def _probe(simfile, dll_path):
    """Chapter 4 only, in its own child process; no Chapter 6 calls."""
    api = _API(dll_path)
    real, integer, charp = C.c_double, C.c_int, C.c_char_p
    rp, ip = C.POINTER(real), C.POINTER(integer)
    read = _bind(api.dll, "vs_read_configuration", [charp, ip, ip, rp, rp, rp], None)
    terminate = _bind(api.dll, "vs_terminate_run", [real], None)
    ni, ne = integer(), integer()
    t0, stop, dt = real(), real(), real()
    read(_sim_bytes(simfile), C.byref(ni), C.byref(ne), C.byref(t0), C.byref(stop), C.byref(dt))
    api.check()
    contract = validate_contract(dict(n_import=ni.value, n_export=ne.value,
                                      t_start=t0.value, t_stop=stop.value, t_step=dt.value))
    # Only allocate buffers after verifying the actual counts returned by VS.
    u = (real * N_IMPORT)(15., 0., 0.)
    x = (real * N_EXPORT)()
    api.copy(x)
    api.check()
    if not all(map(math.isfinite, x)):
        raise RuntimeError("Nonfinite initial exports in contract probe")
    # Match the validated two-second Chapter 4 diagnostic, without exceeding TSTOP.
    span = 2.0 if stop.value < 0 else min(2.0, stop.value - t0.value)
    nsteps = int(math.floor(span / dt.value + 1e-8))
    if nsteps < 1:
        raise ValueError("Contract probe has no solver steps")
    for k in range(nsteps):
        t = t0.value + (k + 1) * dt.value
        status = api.integrate(t, u, x)
        api.check()
        if status or not all(map(math.isfinite, x)):
            raise RuntimeError(f"Contract probe integration failed: {status}")
    terminate(t)
    print(CONTRACT_PREFIX + json.dumps(contract, allow_nan=False), flush=True)


def probe_contract(simfile, dll_path, timeout, project_root):
    """Accept contract only after the independent process exits normally."""
    cmd = [sys.executable, "-u", "-X", "faulthandler", str(Path(__file__).resolve()),
           "--probe", str(simfile), str(dll_path)]
    p = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True,
                       errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"TruckSim contract probe exit={p.returncode}: {p.stderr[-2000:]} {p.stdout[-2000:]}")
    records = [s[len(CONTRACT_PREFIX):] for s in p.stdout.splitlines() if s.startswith(CONTRACT_PREFIX)]
    if len(records) != 1:
        raise RuntimeError(f"Missing or ambiguous TruckSim contract: {p.stdout[-2000:]}")
    return validate_contract(json.loads(records[0]))


class KoopmanTruckSimSession:
    """Single-use Chapter 6 session, with persistent native buffers."""
    def __init__(self, simfile, dll_path, contract):
        self.simfile = str(simfile)
        self.dll_path = str(dll_path)
        self.configuration = validate_contract(contract)
        self.current_time = self.configuration["t_start"]
        self.is_running = False
        self._used = False
        self._api = None
        self._u = (C.c_double * N_IMPORT)()
        self._x = (C.c_double * N_EXPORT)()

    def start(self, config):
        if self._used:
            raise RuntimeError("Chapter 6 worker session is single-use")
        self._used = True
        vx = float(config["vx_init"])
        if not math.isfinite(vx):
            raise ValueError("vx_init must be finite in km/h")
        self._api = api = _API(self.dll_path)
        real, charp, ptr = C.c_double, C.c_char_p, C.c_void_p
        read = _bind(api.dll, "vs_setdef_and_read", [charp, ptr, ptr], real)
        statement = _bind(api.dll, "vs_statement", [charp, charp, C.c_int], C.c_int)
        initialize = _bind(api.dll, "vs_initialize", [real, ptr, ptr], None)
        self._terminate = _bind(api.dll, "vs_terminate", [real, ptr], None)
        self._free = _bind(api.dll, "vs_free_all", [], None)
        t0 = read(_sim_bytes(self.simfile), None, None)
        api.check()
        if not math.isclose(t0, self.configuration["t_start"], rel_tol=0., abs_tol=1e-9):
            raise RuntimeError(f"Chapter 6 initial time differs from contract: {t0}")
        code = statement(b"SV_VXS", f" {vx}".encode("ascii"), 1)
        api.check()
        if code != 0:
            raise RuntimeError(f"SV_VXS rejected: {code}")
        initialize(t0, None, None)
        api.check()
        dt = api.step()
        if not math.isclose(dt, self.configuration["t_step"], rel_tol=0., abs_tol=1e-12):
            raise RuntimeError(f"Chapter 6 step differs from contract: {dt}")
        api.copy(self._x)
        api.check()
        if not all(map(math.isfinite, self._x)):
            raise RuntimeError("Nonfinite initial exports")
        self.current_time = float(t0)
        self.is_running = True

    def get_export_array(self):
        if not self.is_running:
            raise RuntimeError("Solver not running")
        return list(self._x)

    def get_time_step(self):
        return self.configuration["t_step"]

    def run(self, t_current, import_array, export_array):
        if not self.is_running:
            raise RuntimeError("Solver not running")
        t = float(t_current)
        if len(import_array) != N_IMPORT or len(export_array) != N_EXPORT:
            raise ValueError("I/O dimension mismatch")
        if not math.isfinite(t) or t <= self.current_time or not all(map(math.isfinite, import_array)):
            raise ValueError("Invalid time or imports")
        self._u[:] = [float(v) for v in import_array]
        # The DLL's output buffer remains the same object from initialization
        # through termination; external arrays are independent snapshots.
        try:
            status = self._api.integrate(t, self._u, self._x)
            self._api.check()
            if status or not all(map(math.isfinite, self._x)):
                raise RuntimeError(f"Native integration failed: t={t}, status={status}")
        except BaseException:
            self.is_running = False  # never call native cleanup on a faulted session
            raise
        self.current_time = t
        return status, list(self._x)

    def stop(self):
        if not self.is_running:
            return
        self.is_running = False  # no repeat termination even if native call fails
        self._terminate(self.current_time, None)
        self._free()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", nargs=2, required=True, metavar=("SIM", "DLL"))
    args = parser.parse_args()
    _probe(*args.probe)
