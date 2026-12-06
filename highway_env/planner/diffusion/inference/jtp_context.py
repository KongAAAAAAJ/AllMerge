"""Live synchronized K2 context for TruckDrive Cab/Trailer inference."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class _VehicleHistory:
    states: deque = field(default_factory=lambda: deque(maxlen=5))
    controls: deque = field(default_factory=lambda: deque(maxlen=4))
    last_time_s: float | None = None


class LiveK2ContextBuilder:
    """Build five synchronized state samples and four applied controls."""

    def __init__(self, config: dict):
        self.config = dict(config)
        self.context_cfg = dict((self.config.get('runtime', {}) or {}).get('context', {}) or {})
        self._histories: dict[int, _VehicleHistory] = {}
        self.sample_dt_s = float(self.context_cfg.get('sample_dt_s', 0.1))
        self.max_gap_tolerance_s = float(self.context_cfg.get('max_gap_tolerance_s', 0.02))
        self.required_states = int(self.context_cfg.get('history_state_steps', 5))
        self.state_dim = int(self.context_cfg.get('state_dim', 5))
        self.export_map = dict(self.context_cfg.get('signal_map', {}).get('exports', {}))
        execution = self.config.get('execution', {}) or {}
        self.execution_dt_s = float(execution.get('dt_s', self.sample_dt_s))
        self.execution_horizon_steps = int(execution.get('horizon_steps', 40))
        self.control_steps = int(execution.get('control_steps', self.execution_horizon_steps))
        if self.sample_dt_s <= 0 or self.max_gap_tolerance_s < 0:
            raise ValueError('Invalid JTP live-context sampling configuration')
        if self.required_states != 5 or self.state_dim not in (5, 11):
            raise ValueError('K2 context requires five history samples and state_dim 5 or 11')
        if self.state_dim == 11 and self.context_cfg.get('reference_point') != 'trucksim_sprung_mass_origin':
            raise ValueError('K2-CabTrailer runtime must use trucksim_sprung_mass_origin')
        if not np.isclose(self.execution_dt_s, self.sample_dt_s, atol=1.0e-8):
            raise ValueError('JTP runtime sample_dt_s must match execution.dt_s')
        if self.control_steps != self.execution_horizon_steps:
            raise ValueError('Current JTP runtime requires identity control interpolation (K=H)')

    def reset(self) -> None:
        self._histories.clear()

    def _read_signal(self, vehicle, name: str, fallback_index: int | None = None):
        export = np.asarray(getattr(vehicle, 'export_array', []), dtype=np.float64).reshape(-1)
        vehicle_map = getattr(vehicle, 'signal_map', None)
        index = vehicle_map.get('exports', {}).get(name) if isinstance(vehicle_map, dict) else None
        if index is None:
            index = self.export_map.get(name)
        if index is None and fallback_index is not None and not self.export_map:
            index = fallback_index
        if index is not None and 0 <= int(index) < export.size:
            return float(export[int(index)])
        return None

    @staticmethod
    def _euler_rates(roll, pitch, p, q, r):
        cosine = float(np.cos(pitch))
        if abs(cosine) < 1.0e-3:
            raise RuntimeError('K2 state conversion is near the Euler pitch singularity')
        roll_rate = p + (q * np.sin(roll) + r * np.cos(roll)) * np.tan(pitch)
        yaw_rate = (q * np.sin(roll) + r * np.cos(roll)) / cosine
        return float(roll_rate), float(yaw_rate)

    def _cab_trailer_state(self, vehicle):
        explicit = getattr(vehicle, 'koopman_state_si', None)
        if explicit is not None:
            state = np.asarray(explicit, dtype=np.float64).reshape(-1)
            if state.shape == (11,) and np.isfinite(state).all():
                return state.astype(np.float32)

        names = (
            ('cab_vx_kmh', 2), ('cab_vy_kmh', 3), ('cab_roll_deg', 6),
            ('cab_roll_rate_deg_s', 7), ('cab_pitch_deg', 8),
            ('cab_pitch_rate_deg_s', 9), ('cab_yaw_rate_deg_s', 11),
            ('cab_yaw_deg', 10), ('trailer_vx_kmh', 27), ('trailer_vy_kmh', 28),
            ('trailer_roll_deg', 31), ('trailer_roll_rate_deg_s', 32),
            ('trailer_pitch_deg', 33), ('trailer_pitch_rate_deg_s', 34),
            ('trailer_yaw_deg', 35), ('trailer_yaw_rate_deg_s', 36),
        )
        values = {name: self._read_signal(vehicle, name, index) for name, index in names}
        if any(value is None for value in values.values()):
            raise RuntimeError('K2-CabTrailer requires the mapped 37-channel TruckSim Export')

        cab_roll = np.deg2rad(values['cab_roll_deg'])
        cab_pitch = np.deg2rad(values['cab_pitch_deg'])
        cab_p = np.deg2rad(values['cab_roll_rate_deg_s'])
        cab_q = np.deg2rad(values['cab_pitch_rate_deg_s'])
        cab_r = np.deg2rad(values['cab_yaw_rate_deg_s'])
        cab_roll_rate, cab_yaw_rate = self._euler_rates(cab_roll, cab_pitch, cab_p, cab_q, cab_r)

        trailer_roll = np.deg2rad(values['trailer_roll_deg'])
        trailer_pitch = np.deg2rad(values['trailer_pitch_deg'])
        trailer_p = np.deg2rad(values['trailer_roll_rate_deg_s'])
        trailer_q = np.deg2rad(values['trailer_pitch_rate_deg_s'])
        trailer_r = np.deg2rad(values['trailer_yaw_rate_deg_s'])
        trailer_roll_rate, trailer_yaw_rate = self._euler_rates(
            trailer_roll, trailer_pitch, trailer_p, trailer_q, trailer_r)
        beta = np.arctan2(
            np.sin(np.deg2rad(values['cab_yaw_deg'] - values['trailer_yaw_deg'])),
            np.cos(np.deg2rad(values['cab_yaw_deg'] - values['trailer_yaw_deg'])))
        state = np.asarray((
            values['cab_vx_kmh'] / 3.6, values['cab_vy_kmh'] / 3.6,
            cab_yaw_rate, cab_roll, cab_roll_rate,
            values['trailer_vx_kmh'] / 3.6, values['trailer_vy_kmh'] / 3.6,
            trailer_yaw_rate, trailer_roll, trailer_roll_rate, beta,
        ), dtype=np.float32)
        if not np.isfinite(state).all():
            raise RuntimeError('Non-finite TruckSim Cab/Trailer K2 state')
        return state

    def _state_from_vehicle(self, vehicle):
        if self.state_dim == 11:
            return self._cab_trailer_state(vehicle)
        explicit = getattr(vehicle, 'koopman_state_si', None)
        if explicit is not None:
            state = np.asarray(explicit, dtype=np.float64).reshape(-1)
            if state.shape == (5,) and np.isfinite(state).all():
                return state.astype(np.float32)
        vx = self._read_signal(vehicle, 'cab_vx_kmh', 2)
        vy = self._read_signal(vehicle, 'cab_vy_kmh', 3)
        roll = self._read_signal(vehicle, 'cab_roll_deg', 6)
        pitch = self._read_signal(vehicle, 'cab_pitch_deg', 8)
        p = self._read_signal(vehicle, 'cab_roll_rate_deg_s', 7)
        q = self._read_signal(vehicle, 'cab_pitch_rate_deg_s', 9)
        r = self._read_signal(vehicle, 'cab_yaw_rate_deg_s', 11)
        if any(value is None for value in (vx, vy, roll, pitch, p, q, r)):
            raise RuntimeError('K2 requires mapped Cab TruckSim state channels')
        roll, pitch, p, q, r = np.deg2rad((roll, pitch, p, q, r))
        roll_rate, yaw_rate = self._euler_rates(roll, pitch, p, q, r)
        return np.asarray((vx / 3.6, vy / 3.6, r, roll, roll_rate), dtype=np.float32)

    def _pose_from_vehicle(self, vehicle):
        if self.state_dim == 11:
            x = self._read_signal(vehicle, 'cab_x_m', 4)
            y = self._read_signal(vehicle, 'cab_y_m', 5)
            yaw = self._read_signal(vehicle, 'cab_yaw_deg', 10)
            if any(value is None for value in (x, y, yaw)):
                raise RuntimeError('K2-CabTrailer requires Cab Xo/Yo/Yaw Export')
            pose = np.asarray((x, y, np.deg2rad(yaw)), dtype=np.float32)
        else:
            pose = np.asarray((*np.asarray(vehicle.position, dtype=np.float64)[:2],
                               float(vehicle.heading)), dtype=np.float32)
        if not np.isfinite(pose).all():
            raise RuntimeError('Non-finite vehicle pose while building JTP context')
        return pose

    def _trailer_pose_from_vehicle(self, vehicle):
        x = self._read_signal(vehicle, 'trailer_x_m', 29)
        y = self._read_signal(vehicle, 'trailer_y_m', 30)
        yaw = self._read_signal(vehicle, 'trailer_yaw_deg', 35)
        if any(value is None for value in (x, y, yaw)):
            raise RuntimeError('K2-CabTrailer requires Trailer Xo_2/Yo_2/Yaw_2 Export')
        pose = np.asarray((x, y, np.deg2rad(yaw)), dtype=np.float32)
        if not np.isfinite(pose).all():
            raise RuntimeError('Non-finite Trailer pose while building K2 context')
        return pose

    @staticmethod
    def _previous_control(vehicle):
        action = getattr(vehicle, 'action', None)
        if not isinstance(action, dict) or 'acceleration' not in action or 'steering' not in action:
            raise RuntimeError('JTP K2 history requires the previously applied acceleration/steering reference')
        control = np.asarray((action['acceleration'], action['steering']), dtype=np.float32)
        if not np.isfinite(control).all():
            raise RuntimeError('Non-finite previous control in JTP K2 history')
        return control

    def _resolve_condition(self, name, vehicle, env, index):
        aliases = {
            'payload_kg': ('koopman_payload_kg', 'payload_kg'),
            'road_mu': ('koopman_road_mu', 'road_mu', 'friction_coefficient', 'mu'),
        }
        value = self.context_cfg.get(name)
        if isinstance(value, (list, tuple)):
            value = value[index]
        elif isinstance(value, dict):
            value = value.get(str(index), value.get('default'))
        if value is None:
            for attr in aliases[name]:
                value = getattr(vehicle, attr, None)
                if value is not None:
                    break
        if value is None:
            truck_cfg = (getattr(env, 'config', {}) or {}).get('TruckSim', {}) or {}
            for attr in (name, *aliases[name]):
                if attr in truck_cfg:
                    value = truck_cfg[attr]
                    break
        if value is None:
            raise RuntimeError(f'JTP requires a known {name}; configure runtime.context.{name}')
        result = float(value)
        if name == 'payload_kg' and result < 0:
            raise ValueError('JTP payload_kg must be nonnegative')
        if name == 'road_mu' and not 0 < result <= 1:
            raise ValueError('JTP road_mu must be in (0,1]')
        return result

    def _update_vehicle_history(self, vehicle, timestamp):
        key = id(vehicle)
        state = self._state_from_vehicle(vehicle)
        history = self._histories.get(key)
        if history is None:
            history = _VehicleHistory()
            history.states.append(state)
            history.last_time_s = timestamp
            self._histories[key] = history
            return history, False
        gap = timestamp - float(history.last_time_s)
        if gap <= 0 or abs(gap - self.sample_dt_s) > self.max_gap_tolerance_s:
            history = _VehicleHistory()
            history.states.append(state)
            history.last_time_s = timestamp
            self._histories[key] = history
            return history, False
        history.controls.append(self._previous_control(vehicle))
        history.states.append(state)
        history.last_time_s = timestamp
        return history, len(history.states) == 5 and len(history.controls) == 4

    def build(self, env) -> dict[str, Any]:
        vehicles = list(env.controlled_vehicles)
        if not vehicles:
            raise RuntimeError('JTP live context requires at least one controlled vehicle')
        env_config = getattr(env, 'config', {}) or {}
        policy_hz = float(env_config.get('policy_frequency', 1.0 / self.sample_dt_s))
        simulation_hz = float(env_config.get('simulation_frequency', policy_hz))
        if (not np.isclose(1.0 / policy_hz, self.sample_dt_s, atol=1.0e-6)
                or not np.isclose(simulation_hz, policy_hz, atol=1.0e-6)):
            raise RuntimeError('Online K2/JTP requires synchronized 10-Hz policy and simulation steps')
        timestamp = float(getattr(env, 'time', np.nan))
        if not np.isfinite(timestamp):
            raise RuntimeError('JTP live K2 context requires env.time')
        histories, ready_flags = [], []
        for vehicle in vehicles:
            history, ready = self._update_vehicle_history(vehicle, timestamp)
            histories.append(history)
            ready_flags.append(ready)
        active_ids = {id(vehicle) for vehicle in vehicles}
        self._histories = {key: value for key, value in self._histories.items() if key in active_ids}
        if not all(ready_flags):
            return {
                'ready': False, 'status': 'history_warmup',
                'history_state_counts': [len(item.states) for item in histories],
                'history_control_counts': [len(item.controls) for item in histories],
                'required_state_count': self.required_states, 'required_control_count': 4,
            }

        state_hist = np.stack([np.stack(list(item.states), axis=0) for item in histories]).astype(np.float32)
        control_hist = np.stack([np.stack(list(item.controls), axis=0) for item in histories]).astype(np.float32)
        pose0 = np.stack([self._pose_from_vehicle(vehicle) for vehicle in vehicles]).astype(np.float32)
        payload = np.asarray([self._resolve_condition('payload_kg', vehicle, env, i)
                              for i, vehicle in enumerate(vehicles)], dtype=np.float32)
        road_mu = np.asarray([self._resolve_condition('road_mu', vehicle, env, i)
                              for i, vehicle in enumerate(vehicles)], dtype=np.float32)
        context = {
            'koopman_state_hist_si': state_hist,
            'koopman_control_hist_si': control_hist,
            'koopman_pose0_si': pose0,
            'koopman_payload_kg': payload,
            'koopman_road_mu': road_mu,
        }
        if self.state_dim == 11:
            context['koopman_trailer_pose0_si'] = np.stack([
                self._trailer_pose_from_vehicle(vehicle) for vehicle in vehicles]).astype(np.float32)
        return {'ready': True, 'status': 'ready', 'context': context}
