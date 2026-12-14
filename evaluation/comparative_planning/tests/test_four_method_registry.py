from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from evaluation.comparative_planning.runner import (
    METHODS, ROOT, _validate_smoke_checkpoint_usage
)


def test_four_methods_are_registered_with_runtime_artifacts():
    config_path = ROOT / "evaluation" / "comparative_planning" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["evaluation"]
    assert tuple(config["methods"]) == METHODS
    assert set(METHODS) == {
        "trace_k2_fuel", "trace_k2_vt_cpfm", "apollo_em", "transfuser_ar"
    }
    assert (ROOT / config["methods"]["apollo_em"]["config"]).is_file()
    assert (ROOT / config["methods"]["transfuser_ar"]["config"]).is_file()
    training = yaml.safe_load((ROOT / config["methods"]["transfuser_ar"]["config"]).read_text(encoding="utf-8"))
    assert config["methods"]["transfuser_ar"]["checkpoint"] == training["control"]["training"]["output_dir"] + "/best.pt"


def test_shared_tracking_config_is_valid():
    config_path = ROOT / "evaluation" / "comparative_planning" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["evaluation"]
    tracking = config["trajectory_tracking"]
    assert tracking["lookahead_distance_m"] > 0.0
    assert tracking["speed_preview_s"] >= 0.0
    assert config["warmup_steps"] == 4


def test_smoke_checkpoint_is_restricted_to_single_episode_pipeline_runs():
    specs = {"transfuser_ar": {"metadata": {"is_smoke_checkpoint": True}}}
    _validate_smoke_checkpoint_usage(specs, 1)
    with pytest.raises(ValueError, match="two-epoch Smoke Train artifact"):
        _validate_smoke_checkpoint_usage(specs, 10)
