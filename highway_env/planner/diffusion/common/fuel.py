"""Shared fuel objectives for TRACE K2-Fuel and independent VT-CPFM evaluation.

VT-CPFM coefficients are required from a calibrated source; no truck-specific
default coefficients are introduced. The power model assumes a flat road.
"""
from __future__ import annotations
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FuelParameters:
    empty_mass_kg: float
    rolling_resistance: float
    drag_coefficient: float
    frontal_area_m2: float
    drivetrain_efficiency: float
    alpha0: float
    alpha1: float
    alpha2: float
    air_density_kg_m3: float = 1.225
    gravity_m_s2: float = 9.81

    def validate(self):
        if min(self.empty_mass_kg, self.rolling_resistance,
               self.drag_coefficient, self.frontal_area_m2,
               self.drivetrain_efficiency, self.air_density_kg_m3) <= 0:
            raise ValueError('Physical coefficients must be positive')
        if not 0 < self.drivetrain_efficiency <= 1:
            raise ValueError('Drivetrain efficiency must be in (0,1]')
        if min(self.alpha0, self.alpha1, self.alpha2) < 0:
            raise ValueError('Fuel coefficients must be nonnegative')


def vt_cpfm_from_states(vx_mps: torch.Tensor, payload_kg: torch.Tensor,
                        params: FuelParameters, dt: float = 0.1):
    """Compute differentiable fuel rate [B,H] in L/s and total volume [B] in L.

    Args:
        vx_mps: predicted (not commanded) longitudinal speeds [B,H+1].
        payload_kg: physical payload [B], held constant across horizon.
        params: calibrated VT-CPFM vehicle coefficients.
    Note:
        alpha0/alpha1/alpha2 are calibrated to return fuel rate in L/s;
        the integrated fuel_total is therefore in L.
    """
    params.validate()
    if vx_mps.ndim != 2 or vx_mps.shape[1] < 2:
        raise ValueError('vx_mps must be [B,H+1]')
    if payload_kg.reshape(-1).numel() != vx_mps.shape[0] or dt <= 0:
        raise ValueError('payload batch and timestep mismatch')
    total_mass = params.empty_mass_kg + payload_kg.reshape(-1, 1).to(vx_mps)
    vx = vx_mps[:, :-1].clamp_min(0)
    ax = (vx_mps[:, 1:] - vx_mps[:, :-1]) / dt
    force = (total_mass * ax + total_mass * params.gravity_m_s2 * params.rolling_resistance
             + .5 * params.air_density_kg_m3 * params.drag_coefficient
             * params.frontal_area_m2 * vx.square())
    power_kw = vx * force / (1000.0 * params.drivetrain_efficiency)
    positive_power_kw = power_kw.clamp_min(0)
    fuel_rate = (params.alpha0 + params.alpha1 * positive_power_kw
                 + params.alpha2 * positive_power_kw.square())
    fuel_volume = fuel_rate * float(dt)
    return {
        'power_kw': power_kw,
        'fuel_rate': fuel_rate,
        'fuel_total': fuel_volume.sum(dim=1),
    }


def ltr_soft_objective(pred_ltr: torch.Tensor):
    """Soft response penalty only; no dynamic stability limit/projection here."""
    if pred_ltr.ndim != 2 or pred_ltr.shape[1] < 2:
        raise ValueError('LTR prediction must be [B,H+1]')
    return pred_ltr[:, 1:].square().mean()


def compute_fuel_objective(prediction: dict, payload_kg: torch.Tensor | None,
                           source: str, *, params: FuelParameters | None = None,
                           dt: float = 0.1) -> torch.Tensor:
    """Return predicted horizon fuel volume [B,M] in liters.

    ``koopman_fuel`` reads the frozen K2-Fuel direct output in liters;
    ``vt_cpfm`` integrates the independent L/s power model; ``none`` disables
    fuel optimization and returns zeros.
    """
    speeds = prediction['speeds']
    if speeds.ndim != 3:
        raise ValueError('Fuel objective expects predicted speeds [B,M,H+1]')
    batch, modes, steps = speeds.shape
    if source == 'none':
        return speeds.new_zeros((batch, modes))
    if source == 'koopman_fuel':
        cumulative = prediction['cumulative_fuel_l']
        if cumulative.shape != (batch, modes, steps - 1):
            raise ValueError('K2-Fuel cumulative output must be [B,M,H] in liters')
        return cumulative[..., -1]
    if source == 'vt_cpfm':
        if params is None:
            raise ValueError('VT-CPFM fuel objective requires calibrated parameters')
        if payload_kg is None:
            raise ValueError('VT-CPFM fuel objective requires physical payload_kg')
        payload = payload_kg.to(speeds).reshape(batch)
        repeated_payload = payload[:, None].expand(batch, modes).reshape(-1)
        result = vt_cpfm_from_states(
            speeds.reshape(batch * modes, steps), repeated_payload, params, dt=dt)
        return result['fuel_total'].reshape(batch, modes)
    raise ValueError(f'Unknown fuel objective source: {source}')
