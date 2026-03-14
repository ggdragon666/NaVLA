from dataclasses import dataclass, field
from typing import List

from habitat.config.default_structured_configs import (
    ActionConfig,
    CollisionsMeasurementConfig,
    HabitatConfig,
    LabSensorConfig,
    MeasurementConfig,
    SimulatorConfig,
    TopDownMapMeasurementConfig,
    SuccessMeasurementConfig
)
from habitat_baselines.config.default_structured_configs import (
    HabitatBaselinesRLConfig,
    PolicyConfig,
    RLConfig,
)
from hydra.core.config_search_path import ConfigSearchPath
from hydra.core.config_store import ConfigStore
from hydra.plugins.search_path_plugin import SearchPathPlugin

cs = ConfigStore.instance()


@dataclass
class ClipObjectGoalSensorConfig(LabSensorConfig):
    type: str = "ClipObjectGoalSensor"
    prompt: str = "Find and go to {category}"
    cache: str = (
        "data/goat-assets/goal_cache/ovon/category_name_clip_embeddings.pkl"
    )


@dataclass
class GoatGoalSensorConfig(LabSensorConfig):
    type: str = "GoatGoalSensor"
    object_cache: str = ""
    language_cache: str = ""
    image_cache: str = ""
    image_cache_encoder: str = ""


@dataclass
class GoatMultiGoalSensorConfig(LabSensorConfig):
    type: str = "GoatMultiGoalSensor"
    object_cache: str = ""
    language_cache: str = ""
    image_cache: str = ""
    image_cache_encoder: str = ""


@dataclass
class GoatTopDownMapConfig(TopDownMapMeasurementConfig):
    type: str = "GoatTopDownMap"
    draw_shortest_path: bool = False


@dataclass
class OVONDistanceToGoalConfig(MeasurementConfig):
    type: str = "OVONDistanceToGoal"
    distance_to: str = "VIEW_POINTS"


@dataclass
class GoatDistanceToGoalConfig(MeasurementConfig):
    type: str = "GoatDistanceToGoal"
    distance_to: str = "VIEW_POINTS"


@dataclass
class GoatSuccessConfig(MeasurementConfig):
    type: str = "GoatSuccess"
    success_distance: float = 0.25


@dataclass
class GoatSPLConfig(MeasurementConfig):
    type: str = "GoatSPL"


@dataclass
class GoatSoftSPLConfig(MeasurementConfig):
    type: str = "GoatSoftSPL"


@dataclass
class GoatDistanceToGoalRewardConfig(MeasurementConfig):
    type: str = "GoatDistanceToGoalReward"
    success_distance: float = 0.25


@dataclass
class ClipImageGoalSensorConfig(LabSensorConfig):
    type: str = "ClipImageGoalSensor"

@dataclass
class ImageSensorConfig(LabSensorConfig):
    type: str = "ImageSensor"

@dataclass
class CacheImageSensorConfig(LabSensorConfig):
    type: str = "CacheImageSensor"

@dataclass
class ClipObjectSensorConfig(LabSensorConfig):
    type: str = "ClipObjectSensor"

@dataclass
class CacheImageGoalSensorConfig(LabSensorConfig):
    type: str = "CacheImageGoalSensor"

@dataclass
class BertTextSensorConfig(LabSensorConfig):
    type: str = "BertTextSensor"


@dataclass
class CacheImageGoalSensorConfig(LabSensorConfig):
    type: str = "CacheImageGoalSensor"
    cache: str = "data/"
    image_cache_encoder: str = ""


@dataclass
class GoatCurrentSubtaskSensorConfig(LabSensorConfig):
    type: str = "GoatCurrentSubtaskSensor"
    sub_task_type: List[str] = field(
        default_factory=lambda: ["object", "description", "image"]
    )

@dataclass
class DiffSubGoalSensorConfig(LabSensorConfig):
    type: str = "DiffSubGoalSensor"


@dataclass
class ClipGoalSelectorSensorConfig(LabSensorConfig):
    type: str = "ClipGoalSelectorSensor"
    image_sampling_probability: float = 0.8


@dataclass
class ImageGoalRotationSensorConfig(LabSensorConfig):
    type: str = "ImageGoalRotationSensor"
    sample_angle: bool = True


@dataclass
class EpisodeStartUUIDSensorConfig(LabSensorConfig):
    type: str = "EpisodeStartUUIDSensor"


@dataclass
class CurrentEpisodeUUIDSensorConfig(LabSensorConfig):
    type: str = "CurrentEpisodeUUIDSensor"


@dataclass
class LanguageGoalSensorConfig(LabSensorConfig):
    type: str = "LanguageGoalSensor"
    cache: str = "data/clip_embeddings/goat/language_nav_train_bert.pkl"
    embedding_dim: int = 768

@dataclass
class InstructionSensorConfig(LabSensorConfig):
    type: str = "InstructionSensor"

@dataclass
class BertInstructionSensorConfig(LabSensorConfig):
    type: str = "BertInstructionSensor"

@dataclass
class VLAInstructionSensorConfig(LabSensorConfig):
    type: str = "VLAInstructionSensor" # 类名

@dataclass
class VLAAudioSensorConfig(LabSensorConfig):
    type: str = "VLAAudioSensor"

@dataclass
class SensorPoseSensorConfig(LabSensorConfig):
    type: str = "SensorPoseSensor"

@dataclass
class AudioSensorConfig(LabSensorConfig):
    type: str = "AudioSensor"

@dataclass
class DemonstrationSensorConfig(LabSensorConfig):
    type: str = "DemonstrationSensor"

@dataclass
class PositionConfig(MeasurementConfig):
    type: str = "Position"

@dataclass
class PathLengthConfig(MeasurementConfig):
    type: str = "PathLength"

@dataclass
class StepsTakenConfig(MeasurementConfig):
    type: str = "StepsTaken"

@dataclass
class NDTWConfig(SuccessMeasurementConfig):
    type: str = "NDTW"
    success_distance: float = 3.0

@dataclass
class OracleSuccessConfig(SuccessMeasurementConfig):
    type: str = "OracleSuccess"
    success_distance: float = 3.0


@dataclass
class AngleSuccessMeasurementConfig(MeasurementConfig):
    type: str = "AngleSuccess"
    success_angle: float = 25.0


@dataclass
class AngleToGoalMeasurementConfig(MeasurementConfig):
    type: str = "AngleToGoal"


@dataclass
class ImageNavRewardMeasurementConfig(MeasurementConfig):
    type: str = "ImageNavReward"
    success_reward: float = 2.5
    angle_success_reward: float = 2.5
    slack_penalty: float = -0.01
    use_atg_reward: bool = True
    use_dtg_reward: bool = True
    use_atg_fix: bool = True
    atg_reward_distance: float = 1.0


@dataclass
class OVONObjectGoalIDMeasurementConfig(MeasurementConfig):
    type: str = "OVONObjectGoalID"
    cache: str = "data/clip_embeddings/ovon_stretch_final_cache.pkl"


@dataclass
class SubtaskStopActionConfig(ActionConfig):
    r"""
    In Goat task only, the subtask stop action is a discrete action.
    When called, the agent will request to stop the subtask.
    """

    type: str = "SubtaskStopAction"


@dataclass
class PolicyFinetuneConfig:
    enabled: bool = False
    lr: float = 1.5e-5
    start_actor_warmup_at: int = 750
    start_actor_update_at: int = 1500
    start_critic_warmup_at: int = 500
    start_critic_update_at: int = 1000


@dataclass
class GOATPolicyConfig(PolicyConfig):
    name: str = "GOATPolicy"
    backbone: str = "resnet50_clip_avgpool"
    use_augmentations: bool = True
    augmentations_name: str = "jitter+shift"
    use_augmentations_test_time: bool = True
    randomize_augmentations_over_envs: bool = False
    rgb_image_size: int = 224
    resnet_baseplanes: int = 32
    avgpooled_image: bool = False
    drop_path_rate: float = 0.0
    freeze_backbone: bool = True
    pretrained_encoder: str = "data/visual_encoders/omnidata_DINO_02.pth"

    clip_model: str = "RN50"
    add_clip_linear_projection: bool = False
    depth_ckpt: str = ""
    late_fusion: bool = False

    finetune: PolicyFinetuneConfig = PolicyFinetuneConfig()

@dataclass
class ILPolicyConfig(PolicyConfig):
    name: str = "GOATPolicy"
    use_iw: bool = True
    distrib_backend: str = "NCCL"
    
    lr: float = 0.001
    encoder_lr: float = 0.0001
    eps: float = 1.0e-5
    wd: float = 1.0e-6
    clip_param: float = 0.2
    num_mini_batch: int = 2
    max_grad_norm: float = 0.2
    num_steps: int = 64
    use_linear_clip_decay: bool = False
    use_linear_lr_decay: bool = True
    reward_window_size: int = 50
    sync_frac: float = 0.6

    pretrained: bool = False
    pretrained_weights: str = "None"

@dataclass
class OVONRLConfig(RLConfig):
    policy: GOATPolicyConfig = GOATPolicyConfig()


@dataclass
class OVONBaselinesRLConfig(HabitatBaselinesRLConfig):
    rl: OVONRLConfig = OVONRLConfig()
    should_load_agent_state: bool = True
    debug: bool = False
    ablate_memory: bool = False

@dataclass
class BaselinesILConfig(HabitatBaselinesRLConfig):
    il: PolicyConfig = ILPolicyConfig()
    rl: OVONRLConfig = OVONRLConfig()
    should_load_agent_state: bool = True
    debug: bool = False
    ablate_memory: bool = False

@dataclass
class NavmeshSettings:
    agent_max_climb: float = 0.20
    cell_height: float = 0.20

@dataclass
class AudioSettings:
    audio_position: List[float] = field(default_factory=list)
    audio_source: str = field(default_factory=str)
    rir_sampling_rate: int = 16000
    use_audio: bool = True

@dataclass
class GOATSimulatorConfig(SimulatorConfig):
    type: str = "GOATSim-v0"
    navmesh_settings: NavmeshSettings = NavmeshSettings()
    audio_settings: AudioSettings = AudioSettings()


@dataclass
class OVONHabitatConfig(HabitatConfig):
    simulator: SimulatorConfig = GOATSimulatorConfig()


# -----------------------------------------------------------------------------
# Register configs in the Hydra ConfigStore
# -----------------------------------------------------------------------------

cs.store(
    group="habitat",
    name="habitat_config_base",
    node=OVONHabitatConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.clip_objectgoal_sensor",
    group="habitat/task/lab_sensors",
    name="clip_objectgoal_sensor",
    node=ClipObjectGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.goat_goal_sensor",
    group="habitat/task/lab_sensors",
    name="goat_goal_sensor",
    node=GoatGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.goat_multi_goal_sensor",
    group="habitat/task/lab_sensors",
    name="goat_multi_goal_sensor",
    node=GoatMultiGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.clip_imagegoal_sensor",
    group="habitat/task/lab_sensors",
    name="clip_imagegoal_sensor",
    node=ClipImageGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.image_sensor",
    group="habitat/task/lab_sensors",
    name="image_sensor",
    node=ImageSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.cacheimage_sensor",
    group="habitat/task/lab_sensors",
    name="cacheimage_sensor",
    node=CacheImageSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.cache_image_goal_sensor",
    group="habitat/task/lab_sensors",
    name="cache_image_goal_sensor",
    node=CacheImageGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.bert_text_sensor",
    group="habitat/task/lab_sensors",
    name="bert_text_sensor",
    node=BertTextSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.clip_object_sensor",
    group="habitat/task/lab_sensors",
    name="clip_object_sensor",
    node=ClipObjectSensorConfig,
)



cs.store(
    package=f"habitat.task.lab_sensors.clip_goal_selector_sensor",
    group="habitat/task/lab_sensors",
    name="clip_goal_selector_sensor",
    node=ClipGoalSelectorSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.cache_instance_imagegoal_sensor",
    group="habitat/task/lab_sensors",
    name="cache_instance_imagegoal_sensor",
    node=CacheImageGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.image_goal_rotation_sensor",
    group="habitat/task/lab_sensors",
    name="image_goal_rotation_sensor",
    node=ImageGoalRotationSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.current_subtask_sensor",
    group="habitat/task/lab_sensors",
    name="current_subtask_sensor",
    node=GoatCurrentSubtaskSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.diffsubgoal_sensor",
    group="habitat/task/lab_sensors",
    name="diffsubgoal_sensor",
    node=DiffSubGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.current_episode_uuid_sensor",
    group="habitat/task/lab_sensors",
    name="current_episode_uuid_sensor",
    node=CurrentEpisodeUUIDSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.episode_start_uuid_sensor",
    group="habitat/task/lab_sensors",
    name="episode_start_uuid_sensor",
    node=EpisodeStartUUIDSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.language_goal_sensor",
    group="habitat/task/lab_sensors",
    name="language_goal_sensor",
    node=LanguageGoalSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.instruction_sensor",
    group="habitat/task/lab_sensors",
    name="instruction_sensor",
    node=InstructionSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.bert_instruction_sensor",
    group="habitat/task/lab_sensors",
    name="bert_instruction_sensor",
    node=BertInstructionSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.vla_instruction_sensor",
    group="habitat/task/lab_sensors",
    name="vla_instruction_sensor", # yaml中通过该项指定
    node=VLAInstructionSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.vla_audio_sensor",
    group="habitat/task/lab_sensors",
    name="vla_audio_sensor", # yaml中通过该项指定
    node=VLAAudioSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.sensor_pose_sensor",
    group="habitat/task/lab_sensors",
    name="sensor_pose_sensor", # yaml中通过该项指定
    node=SensorPoseSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.audio_sensor",
    group="habitat/task/lab_sensors",
    name="audio_sensor",
    node=AudioSensorConfig,
)

cs.store(
    package=f"habitat.task.lab_sensors.demonstration_sensor",
    group="habitat/task/lab_sensors",
    name="demonstration_sensor",
    node=DemonstrationSensorConfig,
)

cs.store(
    package="habitat.task.measurements.position",
    group="habitat/task/measurements",
    name="position",
    node=PositionConfig,
)

cs.store(
    package="habitat.task.measurements.path_length",
    group="habitat/task/measurements",
    name="path_length",
    node=PathLengthConfig,
)

cs.store(
    package="habitat.task.measurements.steps_taken",
    group="habitat/task/measurements",
    name="steps_taken",
    node=StepsTakenConfig,
)

cs.store(
    package="habitat.task.measurements.ndtw",
    group="habitat/task/measurements",
    name="ndtw",
    node=NDTWConfig,
)

cs.store(
    package="habitat.task.measurements.oracle_success",
    group="habitat/task/measurements",
    name="oracle_success",
    node=OracleSuccessConfig,
)

cs.store(
    package="habitat.task.measurements.angle_success",
    group="habitat/task/measurements",
    name="angle_success",
    node=AngleSuccessMeasurementConfig,
)

cs.store(
    package="habitat.task.measurements.goat_distance_to_goal_reward",
    group="habitat/task/measurements",
    name="goat_distance_to_goal_reward",
    node=GoatDistanceToGoalRewardConfig,
)

cs.store(
    package="habitat.task.measurements.goat_distance_to_goal",
    group="habitat/task/measurements",
    name="goat_distance_to_goal",
    node=GoatDistanceToGoalConfig,
)

cs.store(
    package="habitat.task.measurements.angle_to_goal",
    group="habitat/task/measurements",
    name="angle_to_goal",
    node=AngleToGoalMeasurementConfig,
)

cs.store(
    package="habitat.task.measurements.imagenav_reward",
    group="habitat/task/measurements",
    name="imagenav_reward",
    node=ImageNavRewardMeasurementConfig,
)

cs.store(
    package="habitat.task.actions.subtask_stop",
    group="habitat/task/actions",
    name="subtask_stop",
    node=SubtaskStopActionConfig,
)

cs.store(
    package="habitat.task.measurements.ovon_object_goal_id",
    group="habitat/task/measurements",
    name="ovon_object_goal_id",
    node=OVONObjectGoalIDMeasurementConfig,
)

cs.store(
    package="habitat.task.measurements.collisions",
    group="habitat/task/measurements",
    name="collisions",
    node=CollisionsMeasurementConfig,
)

cs.store(
    group="habitat_baselines",
    name="habitat_baselines_rl_config_base",
    node=OVONBaselinesRLConfig,
)

cs.store(
    group="habitat_baselines",
    name="habitat_baselines_rl_config_base",
    node=BaselinesILConfig,
)


class HabitatConfigPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        search_path.append(
            provider="habitat",
            path="pkg://config/tasks/",
        )
