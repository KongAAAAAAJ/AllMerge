"""Differentiable bilinear readouts for TruckSim engine and fuel maps."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from highway_env.vehicle.koopman.data.fuel import BilinearMap


class BilinearMapReadout(nn.Module):
    def __init__(self, csv_path, rpm_upper_clip=None):
        super().__init__()
        path = Path(csv_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[4] / path
        table = BilinearMap.from_csv(path)
        self.register_buffer("rpm_axis", torch.as_tensor(table.rpm_axis, dtype=torch.float32))
        self.register_buffer("throttle_axis", torch.as_tensor(table.throttle_axis, dtype=torch.float32))
        self.register_buffer("values", torch.as_tensor(table.values, dtype=torch.float32))
        self.rpm_upper_clip = float(
            min(table.rpm_axis[-1], rpm_upper_clip)
            if rpm_upper_clip is not None else table.rpm_axis[-1]
        )

    def forward(self, rpm, throttle):
        rpm = torch.clamp(rpm, min=float(self.rpm_axis[0]), max=self.rpm_upper_clip)
        throttle = torch.clamp(
            throttle, min=float(self.throttle_axis[0]), max=float(self.throttle_axis[-1]))
        i = torch.searchsorted(self.rpm_axis, rpm.contiguous(), right=True) - 1
        j = torch.searchsorted(self.throttle_axis, throttle.contiguous(), right=True) - 1
        i = i.clamp(0, self.rpm_axis.numel() - 2)
        j = j.clamp(0, self.throttle_axis.numel() - 2)
        r0, r1 = self.rpm_axis[i], self.rpm_axis[i + 1]
        a0, a1 = self.throttle_axis[j], self.throttle_axis[j + 1]
        wr = (rpm - r0) / (r1 - r0)
        wa = (throttle - a0) / (a1 - a0)
        v00 = self.values[i, j]
        v10 = self.values[i + 1, j]
        v01 = self.values[i, j + 1]
        v11 = self.values[i + 1, j + 1]
        return ((1.0 - wr) * (1.0 - wa) * v00 +
                wr * (1.0 - wa) * v10 +
                (1.0 - wr) * wa * v01 +
                wr * wa * v11)
