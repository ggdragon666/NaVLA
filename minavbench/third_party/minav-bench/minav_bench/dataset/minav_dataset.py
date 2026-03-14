#!/usr/bin/env python3

import json
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import attr
from habitat.core.registry import registry
from habitat.core.simulator import AgentState
from habitat.core.utils import DatasetFloatJSONEncoder
from habitat.datasets.pointnav.pointnav_dataset import (
    CONTENT_SCENES_PATH_FIELD,
    DEFAULT_SCENE_PATH_PREFIX,
    PointNavDatasetV1,
    NavigationGoal
)
from habitat.tasks.nav.instance_image_nav_task import (  # InstanceImageGoalNavEpisode,
    InstanceImageGoal,
    InstanceImageParameters,
)
from habitat.tasks.nav.object_nav_task import ObjectGoal, ObjectViewLocation

from minav_bench.task.minav_task import MinavEpisode

if TYPE_CHECKING:
    from omegaconf import DictConfig

# from minav_bench.il.minav.object_nav_task import ReplayActionSpec


@registry.register_dataset(name="Minav")
class MinavDatasetV1(PointNavDatasetV1):
    r"""
    Class inherited from PointNavDataset that loads Minav dataset.
    """
    episodes: List[MinavEpisode] = []  # type: ignore
    content_scenes_path: str = "{data_path}/content/{scene}.json.gz"

    @staticmethod
    def dedup_goals(dataset: Dict[str, Any]) -> Dict[str, Any]:
        if len(dataset["episodes"]) == 0:
            return dataset

        goals = {}
        for i, ep in enumerate(dataset["episodes"]):
            ep = MinavEpisode(**ep)

            goals_key = ep.goals_key
            if goals_key not in goals:
                goals[goals_key] = ep.goals

            dataset["episodes"][i]["goals"] = []

        dataset["goals"] = goals

        return dataset

    def to_json(self) -> str:
        for i in range(len(self.episodes)):
            self.episodes[i].goals = []

        result = DatasetFloatJSONEncoder().encode(self)

        for i in range(len(self.episodes)):
            goals = self.goals[self.episodes[i].goals_key]
            if not isinstance(goals, list):
                goals = list(goals)
            self.episodes[i].goals = goals

        return result

    def __init__(self, config: Optional["DictConfig"] = None) -> None:
        self.goals = {}
        self.episode_id = 0
        self.id_mapping = json.load(open('data/datasets/minavbench/val_episode_id_mapping.json', 'r'))  # TODO: 放config里
        self.raw_episode_path = 'data/datasets/minavbench/val/{scene}/{raw_id}/episode.json' # TODO
        self.llm_reply = json.load(open('data/datasets/minavbench/llm_reply/llm_reply_val_seen.json', 'r')) # TODO
        super().__init__(config)
        self.episodes = list(self.episodes)

    # @staticmethod
    # def __deserialize_objectnav_goal(
    #     serialized_goal: Dict[str, Any]
    # ) -> ObjectGoal:
    #     g = ObjectGoal(**serialized_goal)

    #     for vidx, view in enumerate(g.view_points):
    #         view_location = ObjectViewLocation(**view)  # type: ignore
    #         view_location.agent_state = AgentState(**view_location.agent_state)  # type: ignore
    #         g.view_points[vidx] = view_location

    #     return g

    # @staticmethod
    # def __deserialize_languagenav_goal(
    #     serialized_goal: Dict[str, Any]
    # ) -> ObjectGoal:
    #     if serialized_goal.get("children_object_categories") is not None:
    #         del serialized_goal["children_object_categories"]

    #     g = ObjectGoal(**serialized_goal)

    #     for vidx, view in enumerate(g.view_points):
    #         view_location = OVONObjectViewLocation(**view)  # type: ignore
    #         view_location.agent_state = AgentState(**view_location.agent_state)  # type: ignore
    #         g.view_points[vidx] = view_location

    #     return g

    # @staticmethod
    # def __deserialize_imagenav_goal(
    #     serialized_goal: Dict[str, Any]
    # ) -> InstanceImageGoal:
    #     g = InstanceImageGoal(**serialized_goal)

    #     for vidx, view in enumerate(g.view_points):
    #         view_location = ObjectViewLocation(**view)  # type: ignore[arg-type]
    #         view_location.agent_state = AgentState(**view_location.agent_state)  # type: ignore[arg-type]
    #         g.view_points[vidx] = view_location

    #     for iidx, params in enumerate(g.image_goals):
    #         g.image_goals[iidx] = InstanceImageParameters(**params)  # type: ignore[arg-type]

    #     return g

    def from_json(
        self, json_str: str, scenes_dir: Optional[str] = None
    ) -> None:
        deserialized = json.loads(json_str)
        if CONTENT_SCENES_PATH_FIELD in deserialized:
            self.content_scenes_path = deserialized[CONTENT_SCENES_PATH_FIELD]

        if len(deserialized["episodes"]) == 0:
            return

        if "goals" not in deserialized:
            deserialized = self.dedup_goals(deserialized)

        self.goals = deserialized["goals"]
        num_filtered_eps = 0

        for i, composite_episode in enumerate(deserialized["episodes"]):
            # get `raw_episode_id`
            scene_id = composite_episode["scene_id"].split('/')[-1].split('.')[0]
            raw_id = self.id_mapping[scene_id][str(composite_episode['episode_id'])]
            raw_episode = json.load(open(self.raw_episode_path.format(scene=scene_id, raw_id=raw_id), 'r'))
            raw_episode_objs = json.load(open(self.raw_episode_path.format(scene=scene_id, raw_id=raw_id).replace('episode.json', 'objects.json'), 'r'))
            composite_episode["raw_episode_id"] = raw_id

            # get `vln_instruction`
            vln_instruction = raw_episode['instruction_gpt']
            for obj in raw_episode_objs:
                obj = list(obj.values())[0]
                vln_instruction = vln_instruction.replace(f"<{obj['object_id']}>", obj['object_category']) # TODO: 换成object_category还是lang_desc呢
            vln_instruction = vln_instruction.replace('..', '.')
            composite_episode["vln_instruction"] = {'text': vln_instruction}

            # get `llm_reply`
            composite_episode["llm_reply"] = self.llm_reply.get(str(composite_episode["episode_id"]), {})

            # get `gt_path`
            gt_path, gt_actions = [raw_episode['start_position']], []
            for step in raw_episode['steps']:
                if step['position'] != gt_path[-1]:
                    gt_path.append(step['position'])
                gt_actions.append(step['action'])
            composite_episode["gt_path"] = {'locations': gt_path, 'actions': gt_actions, 'forward_steps': len(gt_path)-1}

            composite_episode["goals"] = []
            composite_episode = MinavEpisode(**composite_episode)

            composite_episode.episode_id = str(self.episode_id)
            self.episode_id+=1

            if scenes_dir is not None:
                if composite_episode.scene_id.startswith(
                    DEFAULT_SCENE_PATH_PREFIX
                ):
                    composite_episode.scene_id = composite_episode.scene_id[
                        len(DEFAULT_SCENE_PATH_PREFIX) :
                    ]

                composite_episode.scene_id = os.path.join(
                    scenes_dir, "", composite_episode.scene_id
                )

            composite_episode.goals = []

            # for g_index, goal in enumerate(episode.goals):
            #     episode.goals[g_index] = NavigationGoal(**goal)
            goal={'position':composite_episode.task['position'], 'radius':1}
            composite_episode.goals.append(NavigationGoal(**goal))

            self.episodes.append(composite_episode)  # type: ignore [attr-defined]

@registry.register_dataset(name="Minav-objgoal")
class MinavObjectGoalDatasetV1(PointNavDatasetV1):
    r"""
    Class inherited from PointNavDataset that loads Minav dataset.
    """
    episodes: List[MinavEpisode] = []  # type: ignore
    content_scenes_path: str = "{data_path}/content/{scene}.json.gz"

    @staticmethod
    def dedup_goals(dataset: Dict[str, Any]) -> Dict[str, Any]:
        if len(dataset["episodes"]) == 0:
            return dataset

        goals = {}
        for i, ep in enumerate(dataset["episodes"]):
            ep = MinavEpisode(**ep)

            goals_key = ep.goals_key
            if goals_key not in goals:
                goals[goals_key] = ep.goals

            dataset["episodes"][i]["goals"] = []

        dataset["goals"] = goals

        return dataset

    def to_json(self) -> str:
        for i in range(len(self.episodes)):
            self.episodes[i].goals = []

        result = DatasetFloatJSONEncoder().encode(self)

        for i in range(len(self.episodes)):
            goals = self.goals[self.episodes[i].goals_key]
            if not isinstance(goals, list):
                goals = list(goals)
            self.episodes[i].goals = goals

        return result

    def __init__(self, config: Optional["DictConfig"] = None) -> None:
        self.goals = {}
        self.episode_id = 0
        super().__init__(config)
        self.episodes = list(self.episodes)

    def from_json(
        self, json_str: str, scenes_dir: Optional[str] = None
    ) -> None:
        deserialized = json.loads(json_str)
        if CONTENT_SCENES_PATH_FIELD in deserialized:
            self.content_scenes_path = deserialized[CONTENT_SCENES_PATH_FIELD]

        if len(deserialized["episodes"]) == 0:
            return

        if "goals" not in deserialized:
            deserialized = self.dedup_goals(deserialized)

        self.goals = deserialized["goals"]
        num_filtered_eps = 0

        for i, composite_episode in enumerate(deserialized["episodes"]):
            if composite_episode["objs"][-1]['modality']=='object':
                composite_episode["goals"] = []
                composite_episode = MinavEpisode(**composite_episode)

                # composite_episode.episode_id = str(i)
                composite_episode.episode_id = str(self.episode_id)
                self.episode_id+=1

                if scenes_dir is not None:
                    if composite_episode.scene_id.startswith(
                        DEFAULT_SCENE_PATH_PREFIX
                    ):
                        composite_episode.scene_id = composite_episode.scene_id[
                            len(DEFAULT_SCENE_PATH_PREFIX) :
                        ]

                    composite_episode.scene_id = os.path.join(
                        scenes_dir, "", composite_episode.scene_id
                    )

                composite_episode.goals = []

                # for g_index, goal in enumerate(episode.goals):
                #     episode.goals[g_index] = NavigationGoal(**goal)
                goal={'position':composite_episode.task['position'], 'radius':1}
                composite_episode.goals.append(NavigationGoal(**goal))

                self.episodes.append(composite_episode)  # type: ignore [attr-defined]

@registry.register_dataset(name="Minav-imagegoal")
class MinavImageGoalDatasetV1(PointNavDatasetV1):
    r"""
    Class inherited from PointNavDataset that loads Minav dataset.
    """
    episodes: List[MinavEpisode] = []  # type: ignore
    content_scenes_path: str = "{data_path}/content/{scene}.json.gz"

    @staticmethod
    def dedup_goals(dataset: Dict[str, Any]) -> Dict[str, Any]:
        if len(dataset["episodes"]) == 0:
            return dataset

        goals = {}
        for i, ep in enumerate(dataset["episodes"]):
            ep = MinavEpisode(**ep)

            goals_key = ep.goals_key
            if goals_key not in goals:
                goals[goals_key] = ep.goals

            dataset["episodes"][i]["goals"] = []

        dataset["goals"] = goals

        return dataset

    def to_json(self) -> str:
        for i in range(len(self.episodes)):
            self.episodes[i].goals = []

        result = DatasetFloatJSONEncoder().encode(self)

        for i in range(len(self.episodes)):
            goals = self.goals[self.episodes[i].goals_key]
            if not isinstance(goals, list):
                goals = list(goals)
            self.episodes[i].goals = goals

        return result

    def __init__(self, config: Optional["DictConfig"] = None) -> None:
        self.goals = {}
        self.episode_id = 0
        super().__init__(config)
        self.episodes = list(self.episodes)

    def from_json(
        self, json_str: str, scenes_dir: Optional[str] = None
    ) -> None:
        deserialized = json.loads(json_str)
        if CONTENT_SCENES_PATH_FIELD in deserialized:
            self.content_scenes_path = deserialized[CONTENT_SCENES_PATH_FIELD]

        if len(deserialized["episodes"]) == 0:
            return

        if "goals" not in deserialized:
            deserialized = self.dedup_goals(deserialized)

        self.goals = deserialized["goals"]
        num_filtered_eps = 0

        for i, composite_episode in enumerate(deserialized["episodes"]):
            if composite_episode["objs"][-1]['modality']=='image':
                composite_episode["goals"] = []
                composite_episode = MinavEpisode(**composite_episode)

                # composite_episode.episode_id = str(i)
                composite_episode.episode_id = str(self.episode_id)
                self.episode_id+=1

                if scenes_dir is not None:
                    if composite_episode.scene_id.startswith(
                        DEFAULT_SCENE_PATH_PREFIX
                    ):
                        composite_episode.scene_id = composite_episode.scene_id[
                            len(DEFAULT_SCENE_PATH_PREFIX) :
                        ]

                    composite_episode.scene_id = os.path.join(
                        scenes_dir, "", composite_episode.scene_id
                    )

                composite_episode.goals = []

                # for g_index, goal in enumerate(episode.goals):
                #     episode.goals[g_index] = NavigationGoal(**goal)
                goal={'position':composite_episode.task['position'], 'radius':1}
                composite_episode.goals.append(NavigationGoal(**goal))

                self.episodes.append(composite_episode)  # type: ignore [attr-defined]


@registry.register_dataset(name="Minav-languagegoal")
class MinavLanguageGoalDatasetV1(PointNavDatasetV1):
    r"""
    Class inherited from PointNavDataset that loads Minav dataset.
    """
    episodes: List[MinavEpisode] = []  # type: ignore
    content_scenes_path: str = "{data_path}/content/{scene}.json.gz"

    @staticmethod
    def dedup_goals(dataset: Dict[str, Any]) -> Dict[str, Any]:
        if len(dataset["episodes"]) == 0:
            return dataset

        goals = {}
        for i, ep in enumerate(dataset["episodes"]):
            ep = MinavEpisode(**ep)

            goals_key = ep.goals_key
            if goals_key not in goals:
                goals[goals_key] = ep.goals

            dataset["episodes"][i]["goals"] = []

        dataset["goals"] = goals

        return dataset

    def to_json(self) -> str:
        for i in range(len(self.episodes)):
            self.episodes[i].goals = []

        result = DatasetFloatJSONEncoder().encode(self)

        for i in range(len(self.episodes)):
            goals = self.goals[self.episodes[i].goals_key]
            if not isinstance(goals, list):
                goals = list(goals)
            self.episodes[i].goals = goals

        return result

    def __init__(self, config: Optional["DictConfig"] = None) -> None:
        self.goals = {}
        self.episode_id = 0
        super().__init__(config)
        self.episodes = list(self.episodes)

    def from_json(
        self, json_str: str, scenes_dir: Optional[str] = None
    ) -> None:
        deserialized = json.loads(json_str)
        if CONTENT_SCENES_PATH_FIELD in deserialized:
            self.content_scenes_path = deserialized[CONTENT_SCENES_PATH_FIELD]

        if len(deserialized["episodes"]) == 0:
            return

        if "goals" not in deserialized:
            deserialized = self.dedup_goals(deserialized)

        self.goals = deserialized["goals"]
        num_filtered_eps = 0

        for i, composite_episode in enumerate(deserialized["episodes"]):
            if composite_episode["objs"][-1]['modality']=='language':
                composite_episode["goals"] = []
                composite_episode = MinavEpisode(**composite_episode)

                # composite_episode.episode_id = str(i)
                composite_episode.episode_id = str(self.episode_id)
                self.episode_id+=1

                if scenes_dir is not None:
                    if composite_episode.scene_id.startswith(
                        DEFAULT_SCENE_PATH_PREFIX
                    ):
                        composite_episode.scene_id = composite_episode.scene_id[
                            len(DEFAULT_SCENE_PATH_PREFIX) :
                        ]

                    composite_episode.scene_id = os.path.join(
                        scenes_dir, "", composite_episode.scene_id
                    )

                composite_episode.goals = []

                # for g_index, goal in enumerate(episode.goals):
                #     episode.goals[g_index] = NavigationGoal(**goal)
                goal={'position':composite_episode.task['position'], 'radius':1}
                composite_episode.goals.append(NavigationGoal(**goal))

                self.episodes.append(composite_episode)  # type: ignore [attr-defined]


@registry.register_dataset(name="Minav-audiogoal")
class MinavAudioGoalDatasetV1(PointNavDatasetV1):
    r"""
    Class inherited from PointNavDataset that loads Minav dataset.
    """
    episodes: List[MinavEpisode] = []  # type: ignore
    content_scenes_path: str = "{data_path}/content/{scene}.json.gz"

    @staticmethod
    def dedup_goals(dataset: Dict[str, Any]) -> Dict[str, Any]:
        if len(dataset["episodes"]) == 0:
            return dataset

        goals = {}
        for i, ep in enumerate(dataset["episodes"]):
            ep = MinavEpisode(**ep)

            goals_key = ep.goals_key
            if goals_key not in goals:
                goals[goals_key] = ep.goals

            dataset["episodes"][i]["goals"] = []

        dataset["goals"] = goals

        return dataset

    def to_json(self) -> str:
        for i in range(len(self.episodes)):
            self.episodes[i].goals = []

        result = DatasetFloatJSONEncoder().encode(self)

        for i in range(len(self.episodes)):
            goals = self.goals[self.episodes[i].goals_key]
            if not isinstance(goals, list):
                goals = list(goals)
            self.episodes[i].goals = goals

        return result

    def __init__(self, config: Optional["DictConfig"] = None) -> None:
        self.goals = {}
        self.episode_id = 0
        super().__init__(config)
        self.episodes = list(self.episodes)

    def from_json(
        self, json_str: str, scenes_dir: Optional[str] = None
    ) -> None:
        deserialized = json.loads(json_str)
        if CONTENT_SCENES_PATH_FIELD in deserialized:
            self.content_scenes_path = deserialized[CONTENT_SCENES_PATH_FIELD]

        if len(deserialized["episodes"]) == 0:
            return

        if "goals" not in deserialized:
            deserialized = self.dedup_goals(deserialized)

        self.goals = deserialized["goals"]
        num_filtered_eps = 0

        for i, composite_episode in enumerate(deserialized["episodes"]):
            if composite_episode["objs"][-1]['modality']=='audio':
                composite_episode["goals"] = []
                composite_episode = MinavEpisode(**composite_episode)

                # composite_episode.episode_id = str(i)
                composite_episode.episode_id = str(self.episode_id)
                self.episode_id+=1

                if scenes_dir is not None:
                    if composite_episode.scene_id.startswith(
                        DEFAULT_SCENE_PATH_PREFIX
                    ):
                        composite_episode.scene_id = composite_episode.scene_id[
                            len(DEFAULT_SCENE_PATH_PREFIX) :
                        ]

                    composite_episode.scene_id = os.path.join(
                        scenes_dir, "", composite_episode.scene_id
                    )

                composite_episode.goals = []

                # for g_index, goal in enumerate(episode.goals):
                #     episode.goals[g_index] = NavigationGoal(**goal)
                goal={'position':composite_episode.task['position'], 'radius':1}
                composite_episode.goals.append(NavigationGoal(**goal))

                self.episodes.append(composite_episode)  # type: ignore [attr-defined]

# @registry.register_dataset(name="Minav-Il")
# class MinavDatasetV1(PointNavDatasetV1):
#     r"""
#     Class inherited from PointNavDataset that loads Minav dataset.
#     """
#     episodes: List[MinavEpisode] = []  # type: ignore
#     content_scenes_path: str = "{data_path}/content/{scene}.json.gz"

#     @staticmethod
#     def dedup_goals(dataset: Dict[str, Any]) -> Dict[str, Any]:
#         if len(dataset["episodes"]) == 0:
#             return dataset

#         goals = {}
#         for i, ep in enumerate(dataset["episodes"]):
#             ep = MinavEpisode(**ep)

#             goals_key = ep.goals_key
#             if goals_key not in goals:
#                 goals[goals_key] = ep.goals

#             dataset["episodes"][i]["goals"] = []

#         dataset["goals"] = goals

#         return dataset

#     def to_json(self) -> str:
#         for i in range(len(self.episodes)):
#             self.episodes[i].goals = []

#         result = DatasetFloatJSONEncoder().encode(self)

#         for i in range(len(self.episodes)):
#             goals = self.goals[self.episodes[i].goals_key]
#             if not isinstance(goals, list):
#                 goals = list(goals)
#             self.episodes[i].goals = goals

#         return result

#     def __init__(self, config: Optional["DictConfig"] = None) -> None:
#         self.goals = {}
#         self.episode_id = 0
#         super().__init__(config)
#         self.episodes = list(self.episodes)

#     def from_json(
#         self, json_str: str, scenes_dir: Optional[str] = None
#     ) -> None:
#         deserialized = json.loads(json_str)
#         if CONTENT_SCENES_PATH_FIELD in deserialized:
#             self.content_scenes_path = deserialized[CONTENT_SCENES_PATH_FIELD]

#         if len(deserialized["episodes"]) == 0:
#             return

#         if "goals" not in deserialized:
#             deserialized = self.dedup_goals(deserialized)

#         self.goals = deserialized["goals"]
#         num_filtered_eps = 0

#         for i, composite_episode in enumerate(deserialized["episodes"]):
#             composite_episode["goals"] = []
#             composite_episode = MinavEpisode(**composite_episode)

#             composite_episode.episode_id = str(self.episode_id)
#             self.episode_id+=1

#             if (
#                 composite_episode.reference_replay is not None
#                 and len(composite_episode.reference_replay) > 500
#             ):
#                 continue

#             if composite_episode.reference_replay is not None:
#                 for i, replay_step in enumerate(composite_episode.reference_replay):
#                     replay_step["agent_state"] = None
#                     composite_episode.reference_replay[i] = ReplayActionSpec(**replay_step)

#             if scenes_dir is not None:
#                 if composite_episode.scene_id.startswith(
#                     DEFAULT_SCENE_PATH_PREFIX
#                 ):
#                     composite_episode.scene_id = composite_episode.scene_id[
#                         len(DEFAULT_SCENE_PATH_PREFIX) :
#                     ]

#                 composite_episode.scene_id = os.path.join(
#                     scenes_dir, "", composite_episode.scene_id
#                 )

#             composite_episode.goals = []

#             goal={'position':composite_episode.task['position'], 'radius':1}
#             composite_episode.goals.append(NavigationGoal(**goal))

#             self.episodes.append(composite_episode)  # type: ignore [attr-defined]