"""MJLab configuration for the shared RPL action term."""

from dataclasses import dataclass

from mjlab.managers.action_manager import ActionTermCfg


@dataclass(kw_only=True)
class RplJointControlCfg(ActionTermCfg):
    randomize_delay: bool = True
    increment_episode_count: bool = True

    def build(self, env):
        from rpl_mjlab.robots.g1.joint_control import RplJointControl

        return RplJointControl(self, env)
