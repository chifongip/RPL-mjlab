"""Resolve the released DAgger-MA task and policy preset."""

from copy import deepcopy
import json
from pathlib import Path

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

from rpl_mjlab.tasks.loco_manip import make_loco_manip_cfg
from rpl_mjlab.tasks.observation_history import HistoryCfg

_PRESET = json.loads(Path(__file__).with_name("distill_preset.json").read_text())


def distillation_settings():
    return deepcopy(_PRESET)


def _depth_frame(env):
    return env.depth_camera.observations()


def make_distill_task_cfg(num_envs, seed, camera, rank=0, *, mid_terrain_stop=False):
    cfg = make_loco_manip_cfg("mixed", distill=True, mid_terrain_stop=mid_terrain_stop)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed + rank
    cfg.randomization_seed = seed
    cfg.scene.terrain.terrain_generator.seed = seed + rank
    cfg.depth_camera = camera
    cfg.observations["perception_obs"] = ObservationGroupCfg(
        terms={"cam_depth": ObservationTermCfg(func=_depth_frame)},
        concatenate_terms=False,
    )
    cfg.observation_history["perception_obs"] = HistoryCfg(length=2, interval=5)
    return cfg
