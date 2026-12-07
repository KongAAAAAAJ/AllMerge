"""Payload-/friction-conditioned neural Koopman K1-P, K1-F and K2.

K2-Fuel adds direct, differentiable fuel-rate prediction to the shared K2
dynamics. Engine torque remains a bilinear-map auxiliary readout.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from highway_env.vehicle.koopman.models.base_model import NeuralKoopmanK0, rollout_pose, rollout_trailer_pose
from highway_env.vehicle.koopman.models.fuel_readout import BilinearMapReadout

VARIANTS={'K1-P':(0,), 'K1-F':(1,), 'K2':(0,1)}


class ConditionalKoopman(NeuralKoopmanK0):
    def __init__(self, variant='K2', condition_mean=(0.0,0.5), condition_std=(1000.0,0.1),
                 condition_hidden=64, fuel_enabled=False, engine_torque_map_path=None,
                 fuel_rpm_max=2500.0, fuel_density_kg_per_l=0.84,
                 fuel_rate_scale_lps=0.01, engine_torque_scale_nm=1000.0, **kwargs):
        if variant not in VARIANTS:raise ValueError(f'Unknown conditional variant: {variant}')
        if fuel_enabled and variant != 'K2':
            raise ValueError('TruckSim fuel prediction is available only for K2')
        super().__init__(**kwargs)
        self.variant=variant
        indices=VARIANTS[variant]
        self.register_buffer('condition_mean',torch.as_tensor(condition_mean,dtype=torch.float32).reshape(2))
        self.register_buffer('condition_std',torch.as_tensor(condition_std,dtype=torch.float32).reshape(2).clamp_min(1e-5))
        self.condition_hidden=int(condition_hidden)
        d=self.latent_dim
        self.condition_net=nn.Sequential(nn.Linear(len(indices),self.condition_hidden),nn.SiLU(),
                                         nn.Linear(self.condition_hidden,d*(d+2)))
        nn.init.zeros_(self.condition_net[-1].weight)
        nn.init.zeros_(self.condition_net[-1].bias)
        if 0 in indices:
            self.ltr_head=nn.Sequential(nn.Linear(d+1,self.hidden_dim),nn.SiLU(),
                                        nn.Linear(self.hidden_dim,1))
        self.fuel_enabled=bool(fuel_enabled)
        if self.fuel_enabled:
            if not engine_torque_map_path:
                raise ValueError('K2-Fuel requires the TruckSim engine torque map')
            self.engine_rpm_head=nn.Sequential(
                nn.Linear(d,self.hidden_dim),nn.SiLU(),nn.Linear(self.hidden_dim,1))
            self.throttle_head=nn.Sequential(
                nn.Linear(d+2,self.hidden_dim),nn.SiLU(),nn.Linear(self.hidden_dim,1))
            self.engine_torque_map=BilinearMapReadout(engine_torque_map_path)
            self.fuel_rate_head=nn.Sequential(
                nn.LayerNorm(2*d+6),nn.Linear(2*d+6,self.hidden_dim),nn.SiLU(),
                nn.Linear(self.hidden_dim,1))
            self.fuel_rpm_max=float(fuel_rpm_max)
            self.fuel_density_kg_per_l=float(fuel_density_kg_per_l)
            self.fuel_rate_scale_lps=float(fuel_rate_scale_lps)
            self.engine_torque_scale_nm=float(engine_torque_scale_nm)

    def _conditions(self, conditions, batch):
        if conditions is None or conditions.shape != (batch,2):
            raise ValueError(f'{self.variant} needs conditions [B,2] = [payload_kg, road_mu]')
        return (conditions-self.condition_mean)/self.condition_std

    def dynamics_matrices(self, conditions):
        c=self._conditions(conditions,len(conditions))
        delta=self.condition_net(c[:,VARIANTS[self.variant]])
        n=self.latent_dim
        delta_A=delta[:,:n*n].reshape(-1,n,n)
        delta_B=delta[:,n*n:].reshape(-1,n,2)
        return self.A[None]+delta_A, self.B[None]+delta_B

    def forward(self, state_hist, control_hist, future_controls, conditions=None):
        if future_controls.ndim!=3 or future_controls.shape[0]!=len(state_hist) or future_controls.shape[-1]!=2:
            raise ValueError('future_controls must be [B,H,2]')
        A,B=self.dynamics_matrices(conditions)
        z=self.lift(state_hist,control_hist)
        zs=[z]
        for j in range(future_controls.shape[1]):
            u=self.normalize_control(future_controls[:,j])
            z=torch.bmm(A,z.unsqueeze(-1)).squeeze(-1)+torch.bmm(B,u.unsqueeze(-1)).squeeze(-1)
            zs.append(z)
        latent=torch.stack(zs,dim=1)
        return self.decode(latent),latent

    def decode_ltr(self, latent, conditions=None):
        if 0 in VARIANTS[self.variant]:
            c=self._conditions(conditions,len(latent))
            payload=c[:,0:1,None].transpose(1,2).expand(-1,latent.shape[1],-1)
            x=torch.cat((latent,payload),dim=-1)
        else:x=latent
        return torch.tanh(self.ltr_head(x).squeeze(-1))

    def predict_fuel(self, latent, future_controls, dt):
        if not self.fuel_enabled:
            return {}
        rpm=F.softplus(self.engine_rpm_head(latent).squeeze(-1))*1000.0
        normalized_controls=self.normalize_control(future_controls)
        throttle_input=torch.cat((latent[:,:-1],normalized_controls),dim=-1)
        throttle=torch.sigmoid(self.throttle_head(throttle_input).squeeze(-1))
        torque_start=self.engine_torque_map(rpm[:,:-1],throttle)
        torque_end=self.engine_torque_map(rpm[:,1:],throttle)
        torque=0.5*(torque_start+torque_end)
        rpm_start=torch.clamp(rpm[:,:-1],max=self.fuel_rpm_max)/self.fuel_rpm_max
        rpm_end=torch.clamp(rpm[:,1:],max=self.fuel_rpm_max)/self.fuel_rpm_max
        fuel_features=torch.cat((
            latent[:,:-1],latent[:,1:],normalized_controls,
            rpm_start.unsqueeze(-1),rpm_end.unsqueeze(-1),
            throttle.unsqueeze(-1),
            (torque/self.engine_torque_scale_nm).unsqueeze(-1),
        ),dim=-1)
        fuel_rate=F.softplus(self.fuel_rate_head(fuel_features).squeeze(-1))*self.fuel_rate_scale_lps
        fuel_volume=fuel_rate*float(dt)
        return {
            'engine_rpm':rpm,
            'throttle':throttle,
            'engine_torque_nm':torque,
            'fuel_rate_lps':fuel_rate,
            'fuel_volume_l':fuel_volume,
            'cumulative_fuel_l':torch.cumsum(fuel_volume,dim=-1),
        }

    def predict_all(self,state_hist,control_hist,future_controls,initial_pose=None,initial_trailer_pose=None,dt=0.1,conditions=None):
        states,latent=self.forward(state_hist,control_hist,future_controls,conditions)
        result={'states':states,'ltr':self.decode_ltr(latent,conditions),'latent':latent}
        if initial_pose is not None:
            result['pose'] = rollout_pose(states, initial_pose, dt)
        if self.state_dim == 11 and initial_trailer_pose is not None:
            result['trailer_pose'] = rollout_trailer_pose(states, initial_trailer_pose, dt)
        elif self.state_dim == 11 and initial_pose is not None:
            raise ValueError('K2-CabTrailer requires initial_trailer_pose for Trailer pose rollout')
        result.update(self.predict_fuel(latent,future_controls,dt))
        return result

    def settings(self):
        result={**super().settings(),'variant':self.variant,'condition_hidden':self.condition_hidden,
                'fuel_enabled':self.fuel_enabled}
        if self.fuel_enabled:
            result.update({
                'fuel_prediction': 'direct',
                'fuel_rpm_max':self.fuel_rpm_max,
                'fuel_density_kg_per_l':self.fuel_density_kg_per_l,
                'fuel_rate_scale_lps':self.fuel_rate_scale_lps,
                'engine_torque_scale_nm':self.engine_torque_scale_nm,
            })
        return result
