"""Configurable TruckSim VS-API backend for TruckDrive calibration/runtime.

The backend keeps the complete native Import/Export vectors intact.  Semantic
signal names are handled by :mod:`truckdrive_runtime.signal_adapter`; the VS
API itself exposes channel counts and values, but does not expose reliable
physical signal names.  Consequently, Export indices must be verified against
the active TruckSim dataset and must never be inferred from a different model.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Mapping

import numpy as np


class TruckSimBackend:
    """One-process/one-session wrapper around the TruckSim external VS API.

    ``expected_n_import`` and ``expected_n_export`` are optional contracts.
    Passing ``None`` accepts the dimensions reported by the active ``.sim``
    file, which is useful for the raw I/O discovery probe.  Production runs
    should normally keep the expected Import count fixed and set the expected
    Export count after checking the selected dataset.
    """

    def __init__(
        self,
        simfile: str | Path,
        dll_path: str | Path,
        *,
        expected_n_import: int | None = 3,
        expected_n_export: int | None = 37,
        api=None,
        dll_loader=None,
    ):
        self.simfile = Path(simfile).expanduser()
        self.dll_path = Path(dll_path).expanduser()
        self.expected_n_import = None if expected_n_import is None else int(expected_n_import)
        self.expected_n_export = None if expected_n_export is None else int(expected_n_export)
        self.vs = api
        self._dll_loader = dll_loader if dll_loader is not None else ctypes.CDLL
        self._injected_api = api is not None or dll_loader is not None
        self.dll_handle = None
        self.configuration = None
        self.n_import: int | None = None
        self.n_export: int | None = None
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

    def _validate_configuration(self, configuration: Mapping) -> None:
        n_import = int(configuration["n_import"])
        n_export = int(configuration["n_export"])
        dt = float(configuration["t_step"])
        if n_import < 1 or n_export < 1:
            raise ValueError(
                f"TruckSim reported invalid I/O dimensions: imports={n_import}, exports={n_export}"
            )
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"TruckSim reported invalid solver time step: {dt}")
        if self.expected_n_import is not None and n_import != self.expected_n_import:
            raise ValueError(
                f"TruckSim Import count mismatch: expected {self.expected_n_import}, received {n_import}. "
                "Check the Import Variables in the active .sim dataset."
            )
        if self.expected_n_export is not None and n_export != self.expected_n_export:
            raise ValueError(
                f"TruckSim Export count mismatch: expected {self.expected_n_export}, received {n_export}. "
                "Use the raw I/O probe to inspect this dataset before changing the contract."
            )
        self.n_import, self.n_export = n_import, n_export

    def start(
        self,
        *,
        vx_init_kmh: float | None = None,
        statements: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        if self.is_running or self._closed:
            raise RuntimeError("A TruckSimBackend instance owns one native session and cannot be restarted")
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
        self._validate_configuration(self.configuration)

        t0 = self.vs.dll_handle.vs_setdef_and_read(
            self.vs.get_char_pointer(str(self.simfile)), None, None
        )
        self._check_solver_error("vs_setdef_and_read")

        if vx_init_kmh is not None:
            vx = float(vx_init_kmh)
            if not np.isfinite(vx) or vx < 0.0:
                raise ValueError("vx_init_kmh must be finite and nonnegative")
            status = self.vs.Statement("SV_VXS", f" {vx:.12g}")
            if status != 0:
                raise RuntimeError(f"TruckSim rejected SV_VXS={vx:g} km/h (status={status})")
            self._check_solver_error("SV_VXS")

        for keyword, value in (statements or {}).items():
            status = self.vs.Statement(str(keyword), " " + self._statement_text(value))
            if status != 0:
                raise RuntimeError(
                    f"TruckSim rejected initialization statement {keyword!r} (status={status})"
                )
            self._check_solver_error(str(keyword))

        self.current_time = float(t0)
        self.vs.Initialize(self.current_time)
        self._check_solver_error("Initialize")
        initial = np.asarray(self.vs.CopyExportVars(self.n_export), dtype=np.float64)
        if initial.shape != (self.n_export,) or not np.isfinite(initial).all():
            raise RuntimeError(
                f"TruckSim returned an invalid initial Export vector; expected ({self.n_export},)"
            )
        self.exports = initial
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
        if u.shape != (self.n_import,) or not np.isfinite(u).all():
            raise ValueError(
                f"Import vector must be finite with shape ({self.n_import},), got {u.shape}"
            )
        next_time = self.current_time + self.dt
        t_stop = float(self.configuration.get("t_stop", -1.0))
        if t_stop >= 0.0 and next_time > t_stop + 1e-9:
            raise RuntimeError(
                f"Requested integration time {next_time:.6f} exceeds TSTOP={t_stop:.6f}"
            )
        try:
            status, updated = self.vs.IntegrateIO(next_time, u, self.exports)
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
        if updated.shape != (self.n_export,) or not np.isfinite(updated).all():
            self._faulted = True
            raise RuntimeError(
                f"TruckSim returned an invalid Export vector; expected ({self.n_export},)"
            )
        self.current_time = next_time
        self.exports = updated
        return updated.copy()

    def close(self, *, native_terminate: bool = False) -> None:
        if self._closed:
            return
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
