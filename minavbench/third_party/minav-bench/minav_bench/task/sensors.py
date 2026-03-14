import hashlib
import os
import random
import librosa
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from gym import spaces
from habitat.core.embodied_task import EmbodiedTask
from habitat.core.registry import registry
from habitat.core.simulator import RGBSensor, Sensor, SensorTypes, Simulator
from habitat.core.utils import try_cv2_import
from habitat.tasks.nav.nav import NavigationEpisode

from minav_bench.task.minav_task import MinavEpisode
from skimage.measure import block_reduce

import glob
import pickle
from transformers import BertTokenizer, BertModel, BertConfig
from PIL import Image
import torch.nn as nn
from minav_bench.task.pose_utils import get_pose_change, get_start_sim_location, get_sim_location

cv2 = try_cv2_import()

if TYPE_CHECKING:
    from omegaconf import DictConfig

def load_pickle(path):
    file = open(path, "rb")
    data = pickle.load(file)
    return data

@registry.register_sensor
class InstructionSensor(Sensor):

    cls_uuid: str = "instruction"

    def __init__(
        self,
        *args: Any,
        config: "DictConfig",
        **kwargs: Any,
    ):
        # self.cache = load_pickle(config.cache)
        # self.embedding_dim = config.embedding_dim
        # self.observation_space = spaces.Dict()

        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TEXT
    
    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(200, ),
            dtype=np.int64,
        )

    def get_observation(
        self, *args: Any, episode: MinavEpisode, **kwargs
    ):
        token = np.zeros((200), dtype=np.int64)
        instruction_tokens = np.asarray(episode.instruction['instruction_tokens'])
        token[:instruction_tokens.size]=instruction_tokens
        return token

@registry.register_sensor
class BertInstructionSensor(Sensor):

    cls_uuid: str = "bert_instruction"

    def __init__(
        self,
        *args: Any,
        config: "DictConfig",
        **kwargs: Any,
    ):
        # 选择 BERT 预训练模型
        model_name = "bert-base-uncased"  # 你可以换成其他 BERT 变体

        self.tokenizer = BertTokenizer.from_pretrained(model_name)

        # # 添加特殊 token "<image>"
        special_token = "<image>"
        if special_token not in self.tokenizer.vocab:
            self.tokenizer.add_tokens([special_token])
        
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TEXT
    
    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(300, ),
            dtype=np.int64,
        )

    def get_observation(
        self, *args: Any, episode: MinavEpisode, **kwargs
    ):
        token = np.zeros((300), dtype=np.int64)
        instruction_tokens = np.asarray(self.tokenizer(episode.instruction)['input_ids'])
        token[:instruction_tokens.size]=instruction_tokens
        return token


@registry.register_sensor
class VLAInstructionSensor(InstructionSensor):

    cls_uuid: str = "vla_instruction"

    def __init__(
        self,
        *args: Any,
        config: "DictConfig",
        **kwargs: Any,
    ):
        super().__init__(config=config)

    def get_observation(
        self, *args: Any, episode: MinavEpisode, **kwargs
    ):
        observation = {
            "text": episode.instruction,
        }
        return observation

@registry.register_sensor
class AudioSensor(Sensor):

    cls_uuid: str = "audio"

    def __init__(self, *args: Any, sim: Simulator, config: 'DictConfig', **kwargs: Any):
        self._sim = sim
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any):
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.PATH

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        spectrogram = self.compute_spectrogram(np.ones((2, self._sim.sampling_rate)))

        return spaces.Box(
            low=np.finfo(np.float32).min,
            high=np.finfo(np.float32).max,
            shape=spectrogram.shape,
            dtype=np.float32,
        )
    
    @staticmethod
    def compute_spectrogram(audio_data):
        def compute_stft(signal):
            n_fft = 512
            hop_length = 160
            win_length = 400
            stft = np.abs(librosa.stft(signal, n_fft=n_fft, hop_length=hop_length, win_length=win_length))
            stft = block_reduce(stft, block_size=(4, 4), func=np.mean)
            return stft

        channel1_magnitude = np.log1p(compute_stft(audio_data[0]))
        channel2_magnitude = np.log1p(compute_stft(audio_data[1]))
        spectrogram = np.stack([channel1_magnitude, channel2_magnitude], axis=-1)

        return spectrogram

    def get_observation(self, *args: Any, episode: MinavEpisode, **kwargs: Any):
        return self._sim.get_current_spectrogram_observation(self.compute_spectrogram)


@registry.register_sensor
class VLAAudioSensor(AudioSensor):

    cls_uuid: str = "vla_audio"

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        spectrogram = self.compute_spectrogram(np.ones((2, self._sim.sampling_rate)))
        return spaces.Box(
            low=np.finfo(np.float16).min,
            high=np.finfo(np.float16).max,
            shape=spectrogram.shape,
            dtype=np.float16,
        )

    def get_observation(self, *args: Any, episode: MinavEpisode, **kwargs: Any):
        audio, reverb = self._sim.get_audio_and_reverb()
        if audio is None:
            return {"audio": None, "sr": None, "reverb": None}
        else:
            return {
                "audio": audio[0],
                "sr": audio[1],
                "reverb": reverb,
            }

  
@registry.register_sensor
class ImageSensor(Sensor):
    cls_uuid: str = "image"

    def __init__(
        self, *args: Any, sim: Simulator, config: "DictConfig", **kwargs: Any
    ):
        self._sim = sim
        sensors = self._sim.sensor_suite.sensors
        rgb_sensor_uuids = [
            uuid
            for uuid, sensor in sensors.items()
            if isinstance(sensor, RGBSensor)
        ]
        if len(rgb_sensor_uuids) != 1:
            raise ValueError(
                f"ImageGoalNav requires one RGB sensor, {len(rgb_sensor_uuids)} detected"
            )

        (self._rgb_sensor_uuid,) = rgb_sensor_uuids
        self._current_episode_id: Optional[str] = None
        self._current_image_goal = None
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.PATH

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        # (5 224 224 3)
        self.max_images = 5
        # self.image_shape = self._sim.sensor_suite.observation_spaces.spaces[
        #     self._rgb_sensor_uuid
        # ]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.max_images, 224, 224, 3), dtype=np.uint8
        )

        return self.observation_space

    def _get_pointnav_episode_image_goal(self, episode: NavigationEpisode):
        
        images=np.zeros((self.max_images, 224, 224, 3), dtype=np.uint8)

        for idx, obj in enumerate(episode.objs):
            if obj['modality']=='image':
                obj_id = obj['object_id']
                goal_state = obj['modality_info'][0]
                search_txt = f"fc{goal_state['frame_coverage']:.3f}_s{goal_state['clip_score']:.3f}_cs{goal_state['cropped_clip_score']:.3f}"
                image = glob.glob(f'data/datasets/minavbench/goal_images/{os.path.basename(episode.scene_id).split(".")[0]}/{obj_id}/*{search_txt}.png')[0]
                img = Image.open(image)
                img = cv2.resize(np.array(img), (224, 224), interpolation=cv2.INTER_LINEAR)
                # goal_position = np.array(obj['modality_info'][0]['position'], dtype=np.float32)
                # source_rotation = obj['modality_info'][0]['rotation']
                # goal_observation = self._sim.get_observations_at(
                #     position=goal_position.tolist(), rotation=source_rotation
                # )

                images[idx]=img
        
            return images

    def get_observation(
        self,
        *args: Any,
        observations,
        episode: NavigationEpisode,
        **kwargs: Any,
    ):
        episode_uniq_id = f"{episode.scene_id} {episode.episode_id}"
        if episode_uniq_id == self._current_episode_id:
            return self._current_image_goal

        self._current_image_goal = self._get_pointnav_episode_image_goal(
            episode
        )
        self._current_episode_id = episode_uniq_id

        return self._current_image_goal
    

@registry.register_sensor
class CacheImageSensor(Sensor):
    cls_uuid: str = "cacheimage"

    def __init__(
        self, *args: Any, sim: Simulator, config: "DictConfig", **kwargs: Any
    ):
        self._sim = sim
        split=sim.habitat_config.scene.split('/')[3]
        self.cache_base_dir=f'data/minav-assets/cache/image/{split}ing_embedding'
        sensors = self._sim.sensor_suite.sensors
        rgb_sensor_uuids = [
            uuid
            for uuid, sensor in sensors.items()
            if isinstance(sensor, RGBSensor)
        ]
        if len(rgb_sensor_uuids) != 1:
            raise ValueError(
                f"ImageGoalNav requires one RGB sensor, {len(rgb_sensor_uuids)} detected"
            )
        self._current_scene_id = ""
        (self._rgb_sensor_uuid,) = rgb_sensor_uuids
        self._current_episode_id: Optional[str] = None
        self._current_image_goal = None
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.PATH

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        # (5 224 224 3)
        self.max_images = 5
        # self.image_shape = self._sim.sensor_suite.observation_spaces.spaces[
        #     self._rgb_sensor_uuid
        # ]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(self.max_images, 1024), dtype=np.float32
        )

        return self.observation_space

    def get_observation(
        self,
        *args: Any,
        observations,
        episode: NavigationEpisode,
        **kwargs: Any,
    ):
        episode_id = f"{episode.scene_id}_{episode.episode_id}"
        if self._current_scene_id != episode.scene_id:
            self._current_scene_id = episode.scene_id
            scene_id = episode.scene_id.split("/")[-1].split(".")[0]
            
            self.cache = load_pickle(
                os.path.join(self.cache_base_dir, f"{scene_id}.pkl")
            )

        episode_uniq_id = f"{episode.scene_id} {episode.episode_id}"
        if episode_uniq_id == self._current_episode_id:
            return self._current_image_goal

        images=np.zeros((self.max_images, 1024), dtype=np.float32)

        idx=0
        for obj in episode.objs:
            if obj['modality']=='image':
                obj_id = obj['object_id']
                images[idx]=self.cache[obj_id]
                idx+=1
        
        self._current_image_goal = images

        self._current_episode_id = episode_uniq_id

        return self._current_image_goal

# @registry.register_sensor
# class CacheImageGoalSensor(Sensor):
#     cls_uuid: str = "cache_image_goal"

#     def __init__(
#         self, *args: Any, sim: Simulator, config: "DictConfig", **kwargs: Any
#     ):
#         self._sim = sim
#         self.cache_base_dir='data/minav-assets/cache/image/training_embedding'
#         sensors = self._sim.sensor_suite.sensors
#         rgb_sensor_uuids = [
#             uuid
#             for uuid, sensor in sensors.items()
#             if isinstance(sensor, RGBSensor)
#         ]
#         if len(rgb_sensor_uuids) != 1:
#             raise ValueError(
#                 f"ImageGoalNav requires one RGB sensor, {len(rgb_sensor_uuids)} detected"
#             )
#         self._current_scene_id = ""
#         (self._rgb_sensor_uuid,) = rgb_sensor_uuids
#         self._current_episode_id: Optional[str] = None
#         self._current_image_goal = None
#         super().__init__(config=config)

#     def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
#         return self.cls_uuid

#     def _get_sensor_type(self, *args: Any, **kwargs: Any):
#         return SensorTypes.PATH

#     def _get_observation_space(self, *args: Any, **kwargs: Any):
#         # (5 224 224 3)
#         self.max_images = 1
#         # self.image_shape = self._sim.sensor_suite.observation_spaces.spaces[
#         #     self._rgb_sensor_uuid
#         # ]
#         self.observation_space = spaces.Box(
#             low=0, high=255, shape=(512, 512, 3), dtype=np.float32
#         )

#         return self.observation_space

#     def get_observation(
#         self,
#         *args: Any,
#         observations,
#         episode: NavigationEpisode,
#         **kwargs: Any,
#     ):
#         episode_id = f"{episode.scene_id}_{episode.episode_id}"
#         # if self._current_scene_id != episode.scene_id:
#         #     self._current_scene_id = episode.scene_id
#         #     scene_id = episode.scene_id.split("/")[-1].split(".")[0]
            
#         #     self.cache = load_pickle(
#         #         os.path.join(self.cache_base_dir, f"{scene_id}.pkl")
#         #     )

#         episode_uniq_id = f"{episode.scene_id} {episode.episode_id}"
#         if episode_uniq_id == self._current_episode_id:
#             return self._current_image_goal

#         # images=np.zeros((self.max_images, 1024), dtype=np.float32)

#         assert episode.objs[-1][['modality']]=='image'
#         obj_id = episode.objs[-1]['object_id']
#         images=self.cache[obj_id]

#         goal_state = episode.objs[-1]['modality_info'][0]
#         search_txt = f"fc{goal_state['frame_coverage']:.3f}_s{goal_state['clip_score']:.3f}_cs{goal_state['cropped_clip_score']:.3f}"
#         image = glob.glob(f'data/datasets/minavbench/goal_images/{episode.scene_id}/{obj_id}/*{search_txt}.png')[0]
#         images = Image.open(image)
        
#         self._current_image_goal = images

#         self._current_episode_id = episode_uniq_id

#         return self._current_image_goal


@registry.register_sensor
class CacheImageGoalSensor(Sensor):
    cls_uuid: str = "cache_image_goal"

    def __init__(
        self, *args: Any, sim: Simulator, config: "DictConfig", **kwargs: Any
    ):
        self._sim = sim
        split=sim.habitat_config.scene.split('/')[3]
        self.cache_base_dir=f'data/minav-assets/cache/image/{split}ing_embedding'
        sensors = self._sim.sensor_suite.sensors
        rgb_sensor_uuids = [
            uuid
            for uuid, sensor in sensors.items()
            if isinstance(sensor, RGBSensor)
        ]
        if len(rgb_sensor_uuids) != 1:
            raise ValueError(
                f"ImageGoalNav requires one RGB sensor, {len(rgb_sensor_uuids)} detected"
            )
        self._current_scene_id = ""
        (self._rgb_sensor_uuid,) = rgb_sensor_uuids
        self._current_episode_id: Optional[str] = None
        self._current_image_goal = None
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.PATH

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        # (5 224 224 3)
        # self.max_images = 1
        # self.image_shape = self._sim.sensor_suite.observation_spaces.spaces[
        #     self._rgb_sensor_uuid
        # ]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(1024,), dtype=np.float32
        )

        return self.observation_space

    def get_observation(
        self,
        *args: Any,
        observations,
        episode: NavigationEpisode,
        **kwargs: Any,
    ):
        episode_id = f"{episode.scene_id}_{episode.episode_id}"
        if self._current_scene_id != episode.scene_id:
            self._current_scene_id = episode.scene_id
            scene_id = episode.scene_id.split("/")[-1].split(".")[0]
            
            self.cache = load_pickle(
                os.path.join(self.cache_base_dir, f"{scene_id}.pkl")
            )

        episode_uniq_id = f"{episode.scene_id} {episode.episode_id}"
        if episode_uniq_id == self._current_episode_id:
            return self._current_image_goal

        # images=np.zeros((self.max_images, 1024), dtype=np.float32)

        idx=0
        obj=episode.objs[-1]
        # for obj in episode.objs:

        if obj['modality']=='image':
        # assert obj['modality']=='image'
            obj_id = obj['object_id']
            # images[idx]=self.cache[obj_id]
                    # idx+=1
            
            self._current_image_goal = self.cache[obj_id][0]

            self._current_episode_id = episode_uniq_id

            return self._current_image_goal
        else:
            return np.zeros((1024,))

@registry.register_sensor
class BertTextSensor(Sensor):

    cls_uuid: str = "bert_text"

    def __init__(
        self, *args: Any, sim: Simulator, config: "DictConfig", **kwargs: Any
    ):  
        self._current_scene_id = ""
        split=sim.habitat_config.scene.split('/')[3]
        self.cache_base_dir=f'data/minav-assets/cache/language/{split}ing_embedding'
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TEXT
    
    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(768, ),
            dtype=np.float32,
        )

    def get_observation(
        self, *args: Any, episode: MinavEpisode, **kwargs
    ):
        episode_id = f"{episode.scene_id}_{episode.episode_id}"
        if self._current_scene_id != episode.scene_id:
            self._current_scene_id = episode.scene_id
            scene_id = episode.scene_id.split("/")[-1].split(".")[0]
            
            self.cache = load_pickle(
                os.path.join(self.cache_base_dir, f"{scene_id}.pkl")
            )

        obj = episode.objs[-1]

        if obj['modality']=='language':
            obj_id = obj['object_id']
            text_embedding=self.cache[obj_id][0]
            return text_embedding
        else:
            return np.zeros((768,))



@registry.register_sensor
class ClipObjectSensor(Sensor):

    cls_uuid: str = "clip_object"

    def __init__(
        self, *args: Any, sim: Simulator, config: "DictConfig", **kwargs: Any
    ):
        self._current_scene_id = ""
        split=sim.habitat_config.scene.split('/')[3]
        self.cache_base_dir=f'data/minav-assets/cache/object/{split}ing_embedding'
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TEXT
    
    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(1024, ),
            dtype=np.float32,
        )

    def get_observation(
        self, *args: Any, episode: MinavEpisode, **kwargs
    ):
        episode_id = f"{episode.scene_id}_{episode.episode_id}"
        if self._current_scene_id != episode.scene_id:
            self._current_scene_id = episode.scene_id
            scene_id = episode.scene_id.split("/")[-1].split(".")[0]
            
            self.cache = load_pickle(
                os.path.join(self.cache_base_dir, f"{scene_id}.pkl")
            )

        obj = episode.objs[-1]

        if obj['modality']=='object':
        # assert obj['modality']=='image'
            obj_id = obj['object_id']
            obj_embedding=self.cache[obj_id][0]            

            return obj_embedding
        else:
            return np.zeros((1024,))
    
@registry.register_sensor
class DiffSubGoalSensor(Sensor):

    cls_uuid: str = "diffsubgoal"

    def __init__(
        self, *args: Any, sim: Simulator, config: "DictConfig", **kwargs: Any
    ):
        self._current_scene_id = ""
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TEXT
    
    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=0, high=4, shape=(1,), dtype=np.int32
        )

    def get_observation(
        self, *args: Any, episode: MinavEpisode, **kwargs
    ):
        if episode.objs[-1]['modality']=='language':
            return 0
        elif episode.objs[-1]['modality']=='object':
            return 1
        elif episode.objs[-1]['modality']=='image':
            return 2
        elif episode.objs[-1]['modality']=='audio':
            return 3
        

        # return obj_embedding


@registry.register_sensor
class SensorPoseSensor(Sensor):
    """It is a senor to get sensor's pose for map
    """
    def __init__(self, sim: Simulator, config,  *args: Any, **kwargs: Any) -> None:
        super().__init__(config=config)
        self._sim = sim
        self.episode_start = False
        self.last_sim_location = get_sim_location(self._sim)
        self.sensor_pose = [0., 0., 0.] # initialize last sensor pose as [0,0,0]
    
    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return "sensor_pose"
    
    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TACTILE
    
    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(low=-100., high=100, shape=(3,), dtype=np.float32)

    def get_observation(self, observations, *args: Any, episode, **kwargs: Any):
        if not self.episode_start:
            start_position = episode.start_position
            start_rotation = np.quaternion(episode.start_rotation[-1], *episode.start_rotation[:-1])
            self.last_sim_location = get_start_sim_location(start_position, start_rotation)
            self.episode_start = True
        dx, dy, do, self.last_sim_location = get_pose_change(self._sim, self.last_sim_location)
        self.sensor_pose = [dx, dy, do]
        
        return self.sensor_pose