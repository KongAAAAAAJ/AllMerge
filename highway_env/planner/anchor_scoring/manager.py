"""A2 safety-scoring adapter. A1 uses planner.a1_anchor_manager."""
from __future__ import annotations

import hashlib
import time
import torch

from highway_env.planner.adaptive_anchors import (
    AdaptiveCandidateBuilder,
)
from .model import AnchorSafetyScorer, select_anchors
from .config import resolve_a2_config


DEFAULT_CANDIDATE_CONFIG = {
    "config_path": "configs/anchors/control_candidate_pool.yaml"
}


class AdaptiveAnchorManager:
    runtime_kind = "a2"
    """A2: safety-ranked Top-R followed by the same joint diversity selection."""

    def __init__(self, config, *, device="cpu", num_selected=None, vehicle_model=None):
        self.config = resolve_a2_config(config)
        self.runtime_kind = 'a3' if self.config.get('strategy') == 'a3' else 'a2'
        self.vehicle_model = vehicle_model
        generation = self.config.get("candidate_generation", DEFAULT_CANDIDATE_CONFIG)
        self.builder = AdaptiveCandidateBuilder(generation)
        # Persist effective settings, so diffusion checkpoints do not depend on YAML changes.
        self.config['candidate_generation'] = self.builder.resolved_config
        self.num_selected = int(
            num_selected if num_selected is not None
            else self.config.get("num_selected", 10)
        )
        if self.config.get("top_r") is None:
            fraction = float(self.config.get("top_r_fraction", 0.5555556))
            if not 0.0 < fraction <= 1.0:
                raise ValueError("top_r_fraction must be in (0,1]")
            self.top_r = max(
                self.num_selected, int(round(self.builder.num_candidates * fraction))
            )
        else:
            self.top_r = max(self.num_selected, int(self.config["top_r"]))
        if not 1 <= self.num_selected <= self.top_r <= self.builder.num_candidates:
            raise ValueError(
                "A2 requires 1 <= num_selected <= top_r <= "
                f"{self.builder.num_candidates}"
            )
        checkpoint = self.config.get("scorer_checkpoint")
        if not checkpoint:
            raise ValueError("A2 adaptive selection requires a trained scorer_checkpoint")
        from highway_env.planner.diffusion.config.experiment import (
            project_root, resolve_repo_file,
        )
        checkpoint = resolve_repo_file(checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f'{self.runtime_kind.upper()} safety scorer checkpoint missing: {checkpoint}'
            )

        # Freeze the exact scorer artifact used by this planner. A relative path
        # is retained when the file is inside the repository; external test or
        # experiment artifacts are recorded as absolute paths.
        try:
            stored_checkpoint = checkpoint.relative_to(project_root().resolve()).as_posix()
        except ValueError:
            stored_checkpoint = str(checkpoint)
        self.config['scorer_checkpoint'] = stored_checkpoint

        digest = hashlib.sha256()
        with checkpoint.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        self.scorer_checkpoint_sha256 = digest.hexdigest()
        expected_digest = self.config.get('scorer_checkpoint_sha256')
        if expected_digest and expected_digest != self.scorer_checkpoint_sha256:
            raise ValueError(
                f'{self.runtime_kind.upper()} scorer checkpoint content mismatch: '
                f'path={checkpoint}; expected_sha256={expected_digest}; '
                f'actual_sha256={self.scorer_checkpoint_sha256}'
            )
        self.config['scorer_checkpoint_sha256'] = self.scorer_checkpoint_sha256

        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        expected_architecture = 'TRACE_Adaptive_Anchor_Safety_Scorer_V1'
        actual_architecture = payload.get('architecture')
        if actual_architecture != expected_architecture:
            raise ValueError(
                f'Incompatible {self.runtime_kind.upper()} safety scorer checkpoint: '
                f'path={checkpoint}; architecture={actual_architecture!r}; '
                f'expected={expected_architecture!r}; '
                f'payload_keys={sorted(payload.keys())}'
            )
        required = ('model_config', 'candidate_generation', 'model_state', 'teacher_config')
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(
                f'{self.runtime_kind.upper()} scorer checkpoint is missing {missing}: {checkpoint}'
            )
        if self.runtime_kind == 'a3':
            if payload.get('trajectory_model') != 'koopman_k2':
                raise ValueError(
                    f'A3 requires a dynamics-trained scorer: path={checkpoint}; '
                    f'trajectory_model={payload.get("trajectory_model")!r}'
                )
            if not payload.get('k2_sha256') or not isinstance(payload.get('cache_fingerprints'), dict):
                raise ValueError(
                    f'A3 scorer checkpoint has incomplete K2/cache provenance: {checkpoint}'
                )
            self.k2_sha256 = payload['k2_sha256']
            self.cache_fingerprints = payload['cache_fingerprints']
        elif payload.get('trajectory_model', 'kinematic') != 'kinematic':
            raise ValueError(
                f'A2 requires a kinematic scorer: path={checkpoint}; '
                f'trajectory_model={payload.get("trajectory_model")!r}'
            )
        trained_generator = payload.get('candidate_generation') or {}
        # Normalize sparse legacy YAML fragments and fully resolved checkpoint
        # configs through the same builder before comparing candidate semantics.
        trained_builder = AdaptiveCandidateBuilder(trained_generator)
        trained_resolved = getattr(
            trained_builder, "resolved_config",
            getattr(getattr(trained_builder, "base", None), "config", trained_generator),
        )
        runtime_resolved = getattr(
            self.builder, "resolved_config",
            getattr(getattr(self.builder, "base", None), "config",
                    self.config.get("candidate_generation") or {}),
        )
        if dict(trained_resolved) != dict(runtime_resolved):
            raise ValueError(
                "A2 candidate generator differs from scorer training configuration "
                "after resolving defaults."
            )
        self.scorer = AnchorSafetyScorer(payload.get('model_config')).eval()
        self.scorer.load_state_dict(payload['model_state'], strict=True)
        for param in self.scorer.parameters():
            param.requires_grad_(False)
        self.scorer.to(device)
        self.last_latency_ms = 0.0
        self.last_scores = None
        self.last_selected_indices = None
        self.last_valid_counts = None

    def validate_execution(self):
        if self.runtime_kind == 'a3':
            from highway_env.planner.diffusion.common.dynamics_anchor import k2_identity
            if k2_identity(self.vehicle_model) != self.k2_sha256:
                raise ValueError('A3 scorer/cache and planner use different K2 weights')

    @torch.no_grad()
    def select(self, features, context=None):
        started = time.perf_counter()
        device = features["ego_state"].device
        if next(self.scorer.parameters()).device != device:
            self.scorer.to(device)
        prefix = f'{self.runtime_kind}_candidate_'
        if prefix + 'controls' in features:
            controls = features[prefix + 'controls'].to(device)
            xy = features[prefix + 'trajectories'].to(device)
            mask = features[prefix + 'valid'].to(device)
        else:
            pool = (self.builder.build_control_pool(features) if self.runtime_kind == 'a3'
                    else self.builder.build_batch(features))
            controls = torch.as_tensor(pool['coarse_controls'], device=device)
            mask = torch.as_tensor(pool['mode_valid_mask'], device=device)
            if self.runtime_kind == 'a3':
                from highway_env.planner.diffusion.common.dynamics_anchor import dynamics_anchor_xy
                xy = dynamics_anchor_xy(self.vehicle_model, controls, features, context, mask)
            else:
                xy = torch.as_tensor(pool['coarse_trajectories'], device=device)
        scores = self.scorer(features, controls, xy)
        index = select_anchors(
            scores, controls, xy, mask,
            top_r=self.top_r, num_selected=self.num_selected,
            trajectory_weight=float(self.config.get("trajectory_weight", 1.0)),
            control_weight=float(self.config.get("control_weight", 1.0)),
        )
        batch = torch.arange(controls.shape[0], device=device)[:, None]
        selected = {key: value for key, value in features.items()
                    if not key.startswith(prefix)}
        selected["coarse_controls"] = controls[batch, index]
        selected["coarse_trajectories"] = xy[batch, index]
        selected["mode_valid_mask"] = mask[batch, index]
        self.last_scores = scores.detach()
        self.last_selected_indices = index.detach()
        self.last_valid_counts = mask.sum(dim=1).detach().cpu().tolist()
        self.last_latency_ms = (time.perf_counter() - started) * 1000.0
        return selected
