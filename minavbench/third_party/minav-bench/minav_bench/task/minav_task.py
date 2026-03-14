import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import attr
import habitat_sim
import numpy as np
from habitat.core.embodied_task import EmbodiedTask, SimulatorTaskAction
from habitat.core.logging import logger
from habitat.core.registry import registry
from habitat.tasks.nav.nav import NavigationEpisode, NavigationTask
from habitat.utils.geometry_utils import quaternion_from_coeff
from habitat_sim import bindings as hsim
from habitat_sim.agent.agent import AgentState, SixDOFPose

if TYPE_CHECKING:
    from omegaconf import DictConfig

from minav_bench.il.minav.object_nav_task import ReplayActionSpec


@attr.s(auto_attribs=True, kw_only=True)
class MinavEpisode(NavigationEpisode):
    r"""Minav Episode

    :param object_category: Category of the obect
    """
    instruction: Optional[dict] = None
    task: List[dict] = []
    objs: List[dict] = []
    vln_instruction: Optional[dict] = None
    llm_reply: Optional[dict] = None
    gt_path: Dict = {}
    raw_episode_id: str = ""
    reference_replay: Optional[List[ReplayActionSpec]] = None
    # instruction_vocab: dict

    @property
    def goals_keys(self) -> Dict:
        r"""Dictionary of goals types and corresonding keys"""
        goals_keys = {ep["task_type"]: [] for ep in self.tasks}

        for ep in self.tasks:
            if ep["task_type"] == "objectnav":
                goal_key = (
                    f"{os.path.basename(self.scene_id)}_{ep['object_category']}"
                )

            elif ep["task_type"] in ["imagenav", "languagenav"]:
                sid = os.path.basename(self.scene_id)
                for x in [".glb", ".basis"]:
                    sid = sid[: -len(x)] if sid.endswith(x) else sid
                goal_key = f"{sid}_{ep['goal_object_id']}"

            goals_keys[ep["task_type"]].append(goal_key)

        return goals_keys

    def goals_keys_with_sequence(self) -> str:
        r"""The key to retrieve the goals"""
        goals_keys = []

        for ep in self.tasks:
            if ep["task_type"] == "objectnav":
                goal_key = (
                    f"{os.path.basename(self.scene_id)}_{ep['object_category']}"
                )

            elif ep["task_type"] in ["imagenav", "languagenav"]:
                sid = os.path.basename(self.scene_id)
                for x in [".glb", ".basis"]:
                    sid = sid[: -len(x)] if sid.endswith(x) else sid
                goal_key = f"{sid}_{ep['goal_object_id']}"

            # elif ep["task_type"] == "languagenav":
            #     goal_key = f"{os.path.basename(self.scene_id)}_{ep['object_instance_id']}"

            goals_keys.append(goal_key)

        return goals_keys


@registry.register_task(name="Minav")
class MinavTask(NavigationTask):  # TODO
    r"""A GOAT Task class for a task specific methods.
    Used to explicitly state a type of the task in config.
    """
    # is_sub_task_stop_called: bool = False
    # active_subtask_idx: int = 0
    last_action: Optional[SimulatorTaskAction] = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_action = None

    def reset(self, *args: Any, **kwargs: Any) -> None:
        self.last_action = None
        return super().reset(*args, **kwargs)

    # def _subtask_stop_called(self, *args: Any, **kwargs: Any) -> bool:
    #     return isinstance(self.last_action, SubtaskStopAction)

    def _check_episode_is_active(
        self, episode, *args: Any, **kwargs: Any
    ) -> bool:
        return not getattr(
            self, "is_stop_called", False
        )

    def step(self, action: Dict[str, Any], episode: MinavEpisode):
        action_name = action["action"]
        if "action_args" not in action or action["action_args"] is None:
            action["action_args"] = {}
        if isinstance(action_name, (int, np.integer)):
            action_name = self.get_action_name(action_name)
        task_action = self.actions[action_name]
        observations = super().step(action, episode)
        self.last_action = task_action
        return observations

@registry.register_task(name="MinavOracleStop")
class MinavOracleStopTask(NavigationTask):  # TODO
    r"""A GOAT Task class for a task specific methods.
    Used to explicitly state a type of the task in config.
    """
    # is_sub_task_stop_called: bool = False
    # active_subtask_idx: int = 0
    last_action: Optional[SimulatorTaskAction] = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_action = None
        self.last_observation = None
        self._success_distance = self._config.measurements.success.success_distance

    def reset(self, *args: Any, **kwargs: Any) -> None:
        self.last_action = None
        return super().reset(*args, **kwargs)

    # def _subtask_stop_called(self, *args: Any, **kwargs: Any) -> bool:
    #     return isinstance(self.last_action, SubtaskStopAction)

    def _check_episode_is_active(
        self, episode, *args: Any, **kwargs: Any
    ) -> bool:
        return not getattr(
            self, "is_stop_called", False
        )

    def step(self, action: Dict[str, Any], episode: MinavEpisode):
        action_name = action["action"]
        if "action_args" not in action or action["action_args"] is None:
            action["action_args"] = {}
        observations: Any = {}

        if isinstance(action_name, (int, np.integer)): 
            self._step_single_action(
                observations, action_name, action, episode
            )
        # if action_name=='stop':
        #     return self.last_observation

        observations.update(
            self.sensor_suite.get_observations(
                observations=observations,
                episode=episode,
                action=action,
                task=self,
            )
        )

        if action_name==0:
            self.is_stop_called = False

        if self.measurements.measures['distance_to_goal'].get_metric() < self._success_distance:
            self.is_stop_called = True
            self.measurements.measures['success'].update_metric(episode, self)
            self.measurements.measures['spl'].update_metric(episode, self)
            self.measurements.measures['soft_spl'].update_metric(episode, self)
        
        self._is_episode_active = self._check_episode_is_active(
            observations=observations, action=action, episode=episode
        )
        return observations