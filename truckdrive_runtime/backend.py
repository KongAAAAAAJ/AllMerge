"""Configurable TruckSim VS-API backend for the TruckDrive articulated model.

The backend deliberately does not impose the legacy 19-channel LTR schema.
Each worker process should own one native TruckSim session.  By default,
``close`` releases the Python-side session without calling native shutdown;
this matches the existing project's one-shot worker policy for the current
TruckSim 2016.1 solver DLL.  Enable native termination only after validating
that exact DLL's shutdown behavior.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Mapping

import numpy as np



class TruckSimBackend:
    def __init__(
        self,
        simfile: str | Path,
        dll_path: str | Path,
        *,
        expected_n_import: int = 3,
        expected_n_export: int = 37,
        api=None,
        dll_loader=None,
    ):
        self.simfile = Path(simfile).expanduser()
        self.dll_path = Path(dll_path).expanduser()
        self.expected_n_import = int(expected_n_import)
        self.expected_n_export = int(expected_n_export)
        self.vs = api
        self._dll_loader = dll_loader if dll_loader is not None else ctypes.CDLL
        self._injected_api = api is not None or dll_loader is not None
        self.dll_handle = None
        self.configuration = None
        self.current_time = 0.0
        self.exports = None
        self.is_running = False
        self._faulted = False
        self._closed = False

    def _check_solver_error(self, stage: str) -> None:
        if self.vs.dll_handle.vs_error_occurred():
            getter = getattr(self.vs.dll_handle, "vs_get_error_message", None)
            detail = getter() if getter is not None else b"unknown solver error"
            if isinstance(detail, bytes):
                detail = detail.decode("utf-8", errors="replace")
            raise RuntimeError(f"TruckSim solver error during {stage}: {detail}")

    @staticmethod
    def _statement_text(value) -> str:
        if isinstance(value, str):
            return value
        return f"{float(value):.12g}"

    def start(
        self,
        *,
        vx_init_kmh: float | None,
        statements: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        if self.is_running or self._closed:
            raise RuntimeError("A TruckSimBackend instance owns one native session")
        if not self._injected_api and os.name != "nt":
            raise OSError("TruckSim DLL execution requires Windows")
        if not self.simfile.is_file():
            raise FileNotFoundError(self.simfile)
        if not self.dll_path.is_file() and not self._injected_api:
            raise FileNotFoundError(self.dll_path)

        if self.vs is None:
            from highway_env.vehicle.trucksim_simulation import Simulation
            self.vs = Simulation.VehicleSimulation()
        self.dll_handle = self._dll_loader(str(self.dll_path))
        if not self.vs.get_api(self.dll_handle):
            raise RuntimeError("TruckSim DLL does not expose the required VS API")

        self.configuration = self.vs.ReadConfiguration(str(self.simfile))
        self._check_solver_error("ReadConfiguration")
        actual_imports = int(self.configuration["n_import"])
        actual_exports = int(self.configuration["n_export"])
        if actual_imports != self.expected_n_import:
            raise ValueError(
                f"TruckSim Import count mismatch: expected {self.expected_n_import}, "
                f"received {actual_imports}"
            )
        if actual_exports != self.expected_n_export:
            raise ValueError(
                f"TruckSim Export count mismatch: expected {self.expected_n_export}, "
                f"received {actual_exports}"
            )

        t0 = self.vs.dll_handle.vs_setdef_and_read(
            self.vs.get_char_pointer(str(self.simfile)), None, None
        )
        self._check_solver_error("vs_setdef_and_read")

        if vx_init_kmh is not None:
            vx = float(vx_init_kmh)
            if not np.isfinite(vx) or vx < 0.0:
                raise ValueError("vx_init_kmh must be finite and nonnegative")
            status = self.vs.Statement("SV_VXS", f" {vx}")
            if status != 0:
                raise RuntimeError(f"TruckSim rejected SV_VXS={vx:g} km/h")
            self._check_solver_error("SV_VXS")

        for keyword, value in (statements or {}).items():
            status = self.vs.Statement(str(keyword), " " + self._statement_text(value))
            if status != 0:
                raise RuntimeError(f"TruckSim rejected initialization statement {keyword}")
            self._check_solver_error(str(keyword))

        self.current_time = float(t0)
        self.vs.Initialize(self.current_time)
        self._check_solver_error("Initialize")
        self.exports = np.asarray(
            self.vs.CopyExportVars(actual_exports), dtype=np.float64
        )
        if self.exports.shape != (actual_exports,) or not np.isfinite(self.exports).all():
            raise RuntimeError("TruckSim returned an invalid initial Export vector")
        self.is_running = True
        return self.exports.copy()

    @property
    def dt(self) -> float:
        if self.configuration is None:
            raise RuntimeError("TruckSim has not been initialized")
        return float(self.configuration["t_step"])

    def get_exports(self) -> np.ndarray:
        if not self.is_running:
            raise RuntimeError("TruckSim session is not running")
        return self.exports.copy()

    def step(self, imports) -> np.ndarray:
        if not self.is_running:
            raise RuntimeError("TruckSim session is not running")
        u = np.asarray(imports, dtype=np.float64)
        if u.shape != (self.expected_n_import,) or not np.isfinite(u).all():
            raise ValueError(
                f"Import vector must be finite with shape ({self.expected_n_import},)"
            )
        next_time = self.current_time + self.dt
        t_stop = float(self.configuration.get("t_stop", -1.0))
        if t_stop >= 0.0 and next_time > t_stop + 1e-9:
            raise RuntimeError(
                f"Requested integration time {next_time:.6f} exceeds TSTOP={t_stop:.6f}"
            )
        try:
            status, updated = self.vs.IntegrateIO(
                next_time, u, self.exports
            )
            self._check_solver_error("vs_integrate_io")
        except Exception:
            self._faulted = True
            raise
        if int(status) != 0:
            self._faulted = True
            raise RuntimeError(
                f"TruckSim solver stopped at t={next_time:.6f} with status={status}"
            )
        updated = np.asarray(updated, dtype=np.float64)
        if updated.shape != (self.expected_n_export,) or not np.isfinite(updated).all():
            self._faulted = True
            raise RuntimeError("TruckSim returned an invalid Export vector")
        self.current_time = next_time
        self.exports = updated
        return updated.copy()

    def close(self, *, native_terminate: bool = False) -> None:
        if not self.is_running:
            self._closed = True
            return
        self.is_running = False
        if native_terminate and not self._faulted:
            self.vs.TerminateExternal(self.current_time)
        self._closed = True

    def __enter__(self):
        if not self.is_running:
            raise RuntimeError("Call start() before entering the TruckSimBackend context")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(native_terminate=False)
        return False
