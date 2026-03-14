import os
import cv2
import numpy as np
from numpy import ndarray
from omegaconf import DictConfig
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
from requests_oauthlib import OAuth2Session

import habitat
import habitat_sim
from habitat_sim.utils.common import quat_from_two_vectors, quat_to_coeffs, quat_from_coeffs, quat_from_angle_axis
from habitat_sim._ext.habitat_sim_bindings import SemanticObject
from habitat_sim.agent.agent import AgentConfiguration, AgentState, SixDOFPose
from habitat_sim.simulator import Simulator
from habitat.config import read_write
from habitat.tasks.utils import cartesian_to_polar
from habitat.utils.geometry_utils import (
    quaternion_from_coeff,
    quaternion_rotate_vector,
)
from habitat.utils.geometry_utils import quaternion_to_list
from habitat.utils.visualizations.utils import append_text_to_image, observations_to_image
from habitat.utils.visualizations import fog_of_war
import habitat.utils.visualizations.maps as habitat_maps

from .utils import *
# from lm_utils import *
action2id = {
    "stop": 0,
    "move_forward": 1,
    "turn_left": 2,
    "turn_right": 3,
    "look_up": 4,
    "look_down": 5,
    "subtask_stop": 6
}
id2action = {v: k for k, v in action2id.items()}
EPS_ARRAY = np.array([1e-8, 0.0, 1e-8])

def make_cfg(config_file, scene_id):
    config = habitat.get_config(config_file)
    with read_write(config):
        config.habitat.simulator.scene = scene_id
    return config

def initialize_sim(scene_id: str, config: DictConfig=None, dataset_path: str='data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json') -> None:
    """
    Initialize a new Simulator object with a selected scene and dataset:
    https://aihabitat.org/docs/habitat-sim/habitat_sim.sim.SimulatorConfiguration.html
    """
    if config:
        sim = habitat.sims.make_sim("Sim-v0", config=config.habitat.simulator)
        return sim

    # Backend config: sim.config.sim_cfg
    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = scene_id
    backend_cfg.scene_dataset_config_file = dataset_path
    backend_cfg.load_semantic_mesh = True
    backend_cfg.enable_physics = False

    # Sensors on agent: sim.config.agents[0].sensor_specifications
    sensor_specs = []
    for name, sensor_type in zip(
        ["color", "depth", "semantic"],
        [
            habitat_sim.SensorType.COLOR,
            habitat_sim.SensorType.DEPTH,
            habitat_sim.SensorType.SEMANTIC,
        ],
    ):
        sensor_spec = habitat_sim.CameraSensorSpec()
        sensor_spec.uuid = f"{name}_sensor"
        sensor_spec.sensor_type = sensor_type
        sensor_spec.resolution = [512, 512]
        sensor_spec.position = [0.0, 1.41, 0.0]
        sensor_spec.hfov = 100
        sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        sensor_specs.append(sensor_spec)

    # Agent specifications: sim.config.agent[0].sensor_specifications
    agent_cfg = habitat_sim.agent.AgentConfiguration(
        height=1.41,
        radius=0.17,
        sensor_specifications=sensor_specs,
        action_space={
            "look_up": habitat_sim.ActionSpec(
                "look_up",
                habitat_sim.ActuationSpec(amount=30),
            ),
            "look_down": habitat_sim.ActionSpec(
                "look_down",
                habitat_sim.ActuationSpec(amount=30),
            ),
        },
    )

    # sim = habitat.sims.make_sim("Sim-v0", config=habitat_sim.Configuration(backend_cfg, [agent_cfg]))
    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend_cfg, [agent_cfg]))

    # Set the navmesh
    assert sim.pathfinder.is_loaded, "pathfinder is not loaded!"
    navmesh_settings = habitat_sim.NavMeshSettings()
    navmesh_settings.set_defaults()
    navmesh_settings.agent_height = 1.41
    navmesh_settings.agent_radius = 0.17
    navmesh_settings.agent_max_climb = 0.10
    navmesh_settings.cell_height = 0.05
    navmesh_success = sim.recompute_navmesh(
        sim.pathfinder, navmesh_settings, include_static_objects=False
    )
    # print(sim.pathfinder.nav_mesh_settings)
    assert navmesh_success, "Failed to build the navmesh!"

    return sim

def face_object(object_position: np.array, point: ndarray):
    """force agent to face the object horizontally, no camera movement vertically"""
    cam_normal = (object_position - point) + EPS_ARRAY
    cam_normal[1] = 0
    cam_normal = cam_normal / np.linalg.norm(cam_normal)
    return quat_from_two_vectors(habitat_sim.geo.FRONT, cam_normal)

def observe_obj_from_four_direction(sim, position=None, rotation=[0,1,0,0], target_obj_id=None, save_sensors={"rgb", "depth", "semantic"}, text='', save_dir="tmp/visualization/4ok3usBNeis", mask_others=True):
    """ 从前后左右四个方向观察目标物体, TODO: 相机朝向目标物体 """
    assert position or target_obj_id, "At least one of position, rotation, target_obj_id should be provided."
    def get_observation_delta(base_positon, pos_delta, rot_y_angle):
        position = base_positon + pos_delta
        y_theta = np.deg2rad(rot_y_angle)  # Convert degrees to radians
        rotation = [0, np.sin(y_theta / 2), 0, np.cos(y_theta / 2)]
        observations = sim.get_observations_at(position, rotation)
        return observations

    if target_obj_id:
        obj = sim.semantic_scene.objects[target_obj_id]
        frames = []
        base_position = obj.aabb.center
        base_position[1] = get_floor_height(sim, obj.aabb.center)
        dist = 2 if (sum(obj.aabb.sizes) > 2 or max(obj.aabb.sizes) > 0.5) else 1.5 ## obj足够大就调大观测距离
        for pos_delta, rot_y_angle in zip([[0, 0, -dist], [0, 0, dist], [-dist, 0, 0], [dist, 0, 0]], [180, 0, -90, 90]): ## 前后左右
            observations = get_observation_delta(base_position, pos_delta, rot_y_angle)
            if mask_others:
                semantic_obs = observations["semantic"]
                semantic_obs[semantic_obs != target_obj_id] = 0 ## mask out other objects
                observations["semantic"] = semantic_obs
            observations = {k: v for k, v in observations.items() if k in save_sensors}
            frames.append(observations_to_image(observations, dict()))
        frame = np.concatenate(frames, axis=0)
        if text == '':
            text = f'{obj.id}: sizes={obj.aabb.sizes}, distance={dist}'
        frame = append_text_to_image(frame, text)
        image = Image.fromarray(frame)
        os.makedirs(save_dir, exist_ok=True)
        image.save(os.path.join(save_dir, f"{obj.id}.jpg"))
    else:
        observations = sim.get_observations_at(position, rotation)
        observations = {k: v for k, v in observations.items() if k in save_sensors}
        frame = observations_to_image(observations, dict())
        frame = append_text_to_image(frame, text)
        image = Image.fromarray(frame)
    image.save("tmp/visualize.jpg")

def visualize(env, observations, info, save_dir, text=None, step=None):
    episode = env.current_episode
    ## 1. 保存image
    # rgb + map
    rgb_image = None # TODO: 从observations里拿到RGB
    top_down_map = habitat_maps.colorize_draw_agent_and_fit_to_height(info["top_down_map"], rgb_image.shape[0])
    frame_rgbmap = np.concatenate((rgb_image, top_down_map), axis=1)
    # depth + semantic
    # frame_depth = observations_to_image({"depth": observations["depth"]}, dict())
    # frame_sem = convert_semantic_object_to_mp3d_rgb(observations["semantic"]) if not id2obj else convert_semantic_object_to_hm3d_rgb(observations["semantic"], id2obj)
    # frame_depthsem = np.concatenate([frame_depth, frame_sem], axis=1)

    # 2×2图片，rgb和map在上面，depth和semantic在下面
    frame = frame_rgbmap
    # max_width = max(frame_rgbmap.shape[1], frame_depthsem.shape[1])     # 获取较大的宽度并填充
    # frame_rgbmap_padded = np.pad(frame_rgbmap, ((0, 0), (0, max_width - frame_rgbmap.shape[1]), (0, 0)), mode='constant')
    # frame_depthsem_padded = np.pad(frame_depthsem, ((0, 0), (0, max_width - frame_depthsem.shape[1]), (0, 0)), mode='constant')
    # frame = np.concatenate(
    #     (
    #         frame_rgbmap_padded,
    #         frame_depthsem_padded
    #     ), 
    #     axis=0
    # )

    frame = append_text_to_image(frame, text)
    image = Image.fromarray(frame)
    image.save(os.path.join(save_dir, "current_observation.png"))

    return image

def get_polar_angle(env):
    agent_state = env.sim.get_agent_state()
    # quaternion is in x, y, z, w format
    ref_rotation = agent_state.rotation

    heading_vector = quaternion_rotate_vector(
        ref_rotation.inverse(), np.array([0, 0, -1])
    )

    phi = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
    z_neg_z_flip = np.pi
    return np.array(phi) + z_neg_z_flip

def update_fog_of_war_mask(env, top_down_map, agent_position, _fog_of_war_mask, map_config):
    _fog_of_war_mask = fog_of_war.reveal_fog_of_war(
        top_down_map,
        _fog_of_war_mask,
        agent_position,
        get_polar_angle(env),
        fov=map_config.fog_of_war.fov,
        max_line_len=map_config.fog_of_war.visibility_dist
        / habitat_maps.calculate_meters_per_pixel(
            map_config.map_resolution, sim=env.sim
        ),
    )
    return _fog_of_war_mask

def update_map(env, top_down_map, fog_of_war_mask, map_config):
    agent_position = env.sim.get_agent_state().position
    a_x, a_y = habitat_maps.to_grid(
        agent_position[2],
        agent_position[0],
        (top_down_map.shape[0], top_down_map.shape[1]),
        sim=env.sim,
    )
    # Don't draw over the source point
    # if top_down_map[a_x, a_y] != habitat_maps.MAP_SOURCE_POINT_INDICATOR:
    #     color = 10 + min(
    #         self._step_count * 245 // self._config.max_episode_steps, 245
    #     )

    #     thickness = self.line_thickness
    #     cv2.line(
    #         top_down_map,
    #         self._previous_xy_location,
    #         (a_y, a_x),
    #         color,
    #         thickness=thickness,
    #     )

    fog_of_war_mask = update_fog_of_war_mask(env, top_down_map, np.array([a_x, a_y]), fog_of_war_mask, map_config)

    # self._previous_xy_location = (a_y, a_x)

    info_top_down_map = {
        "map": top_down_map,
        "fog_of_war_mask": fog_of_war_mask,
        "agent_map_coord": (a_x, a_y),
        "agent_angle": get_polar_angle(env),
    }
    return info_top_down_map

def colorize_draw_agent_and_fit_to_height(
    topdown_map_info, output_height: int
):
    r"""Given the output of the TopDownMap measure, colorizes the map, draws the agent,
    and fits to a desired output height

    :param topdown_map_info: The output of the TopDownMap measure
    :param output_height: The desired output height
    """
    top_down_map = topdown_map_info["map"]
    top_down_map = habitat_maps.colorize_topdown_map(
        top_down_map, topdown_map_info["fog_of_war_mask"]
    )
    map_agent_pos = topdown_map_info["agent_map_coord"]
    top_down_map = habitat_maps.draw_agent(
        image=top_down_map,
        agent_center_coord=map_agent_pos,
        agent_rotation=topdown_map_info["agent_angle"],
        agent_radius_px=min(top_down_map.shape[0:2]) // 32,
    )

    # if top_down_map.shape[0] > top_down_map.shape[1]:
    #     top_down_map = np.rot90(top_down_map, 1)

    # scale top down map to align with rgb view
    old_h, old_w, _ = top_down_map.shape
    top_down_height = output_height
    top_down_width = int(float(top_down_height) / old_h * old_w)
    # cv2 resize (dsize is width first)
    top_down_map = cv2.resize(
        top_down_map,
        (top_down_width, top_down_height),
        interpolation=cv2.INTER_CUBIC,
    )

    return top_down_map

def draw_object_on_topdown_map(sim, topdown_map, object_positions, resolution=2, color=(0,0,255)):
    """
    在俯视图上绘制物体位置
    Args:
        sim: Habitat 模拟器
        topdown_map: 俯视图
        object_positions: 物体位置列表，每个位置为 [x, y, z]
        resolution: 每个像素对应的实际距离（单位：米）
    """
    # 获取地图的尺寸
    grid_dimensions = (topdown_map.shape[0], topdown_map.shape[1])
    for pos in object_positions:
        # 将物体的 3D 坐标映射到地图坐标
        if isinstance(pos, tuple):
            pos=pos[0]
        start_point = habitat_maps.to_grid(pos[2], pos[0], grid_dimensions, pathfinder=sim.pathfinder)

        # 绘制物体位置
        cv2.circle(topdown_map, (start_point[1], start_point[0]), radius=3, color=color, thickness=-1)

    return topdown_map


class PoseSampler:
    sim: Simulator
    radius_min: float
    radius_max: float
    radius_step: float
    rot_deg_delta: float
    height_min: float
    height_max: float
    max_vdelta: float
    max_hdelta: float
    pitch_bounds: Tuple[float]
    do_sample_height: bool
    sample_lookat_deg_delta: bool

    def __init__(
        self,
        sim: Simulator,
        r_min: float,
        r_max: float,
        r_step: float,
        rot_deg_delta: float,
        max_vdelta: float = 0.25,
        max_hdelta: float = 0.001,
        h_min: Optional[float] = None,
        h_max: Optional[float] = None,
        pitch_bounds: Tuple[float] = (-np.inf, np.inf),
        sample_lookat_deg_delta: Optional[float] = None,
        np_rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.sim = sim
        self.radius_min = r_min
        self.radius_max = r_max
        self.radius_step = r_step
        self.rot_deg_delta = rot_deg_delta
        self.height_min = h_min
        self.height_max = h_max
        self.max_vdelta = max_vdelta
        self.max_hdelta = max_hdelta
        self.pitch_bounds = pitch_bounds
        self.do_sample_height = h_max is not None and h_min is not None
        self.sample_lookat_deg_delta = sample_lookat_deg_delta
        if np_rng is None:
            np_rng = np.random.default_rng(4)
        self.np_rng = np_rng

    def _get_floor_height(self, search_center: np.ndarray) -> float:
        """Floor height estimation: snap the bbox centroid to the navmesh"""
        point = np.asarray(search_center)[:, None]
        snapped = self.sim.pathfinder.snap_point(point)

        # the centroid should not be lower than the floor
        tries = 0
        while point[1, 0] < snapped[1]:
            point[1, 0] -= 0.05
            snapped = self.sim.pathfinder.snap_point(point)
            tries += 1
            if tries > 40:  # trace 2.0m down.
                break

        return snapped[1]

    def _vsnap_and_validate(self, p: ndarray) -> Tuple[ndarray, bool]:
        """Snap to the navmesh, check horizontal & vertical displacements."""
        snapped = np.asarray(self.sim.pathfinder.snap_point(p))

        is_navigable = self.sim.pathfinder.is_navigable(snapped)
        h_delta = np.linalg.norm(np.array([p[0] - snapped[0], p[2] - snapped[2]]))
        v_delta = abs(p[1] - snapped[1])

        # three conditions:
        valid = is_navigable and v_delta < self.max_vdelta and h_delta < self.max_hdelta

        return snapped, valid

    def sample_agent_poses_radially(
        self,
        search_center: np.ndarray = None,
        obj: SemanticObject = None,
    ) -> List[AgentState]:
        """Generates AgentState.position and AgentState.rotation for all
        navigable agent poses given a radial sampling method about the
        search_center.
        """

        floor_height = self._get_floor_height(search_center)
        search_center = np.array([search_center[0], floor_height, search_center[2]])

        poses: List[AgentState] = []

        for i in range(
            1 + int(np.floor((self.radius_max - self.radius_min) / self.radius_step))
        ):
            r = self.radius_min + i * self.radius_step      ## r∈[0.5, 1.0, 1.5, 2.0]
            for j in range(1 + int(np.floor(360 / self.rot_deg_delta))):
                theta = np.deg2rad(j * self.rot_deg_delta)  ## θ∈[0, 10, 20, ..., 360]
                x_diff = r * np.cos(theta)
                z_diff = r * np.sin(theta)

                pos, valid = self._vsnap_and_validate(  ## 可导航可放置
                    np.array([
                        search_center[0] + x_diff,
                        search_center[1],
                        search_center[2] + z_diff,
                    ])
                )
                if not valid:
                    continue

                # face the object
                EPS_ARRAY = np.array([1e-5, 0.0, 1e-5])
                cam_normal = (search_center - pos) + EPS_ARRAY
                cam_normal[1] = 0
                cam_normal = cam_normal / np.linalg.norm(cam_normal)
                rot = quat_from_two_vectors(habitat_sim.geo.FRONT, cam_normal)

                # sample a left-right turn angle
                if self.sample_lookat_deg_delta is not None:
                    deg = self.np_rng.uniform(
                        -self.sample_lookat_deg_delta,
                        self.sample_lookat_deg_delta,
                    )
                    rot = rot * quat_from_angle_axis(
                        np.deg2rad(deg), habitat_sim.geo.GRAVITY
                    )

                poses.append(AgentState(position=pos, rotation=rot))

        return poses

    def sample_camera_poses(
        self, agent_states: List[AgentState], obj: SemanticObject
    ) -> List[AgentState]:
        """Generates agent states that have the existing agent
        position+rotation with new sensor states.
        """
        new_states = []
        for agent_state in agent_states:
            # infer sensor states
            self.sim.agents[0].set_state(agent_state)
            ss = self.sim.agents[0].get_state().sensor_states

            if self.do_sample_height:
                h = agent_state.position[1] + self.np_rng.uniform(
                    self.height_min, self.height_max
                )
                ss = {
                    k: SixDOFPose(
                        position=np.array([p.position[0], h, p.position[2]]),
                        rotation=p.rotation,
                    )
                    for k, p in ss.items()
                }

            p = ss["rgb"].position - obj.aabb.center
            phi = (np.pi / 2) - np.arccos(p[1] / np.linalg.norm(p))

            # sample an up-down angle
            if self.sample_lookat_deg_delta is not None:
                deg = self.np_rng.uniform(
                    -self.sample_lookat_deg_delta, self.sample_lookat_deg_delta
                )
                phi = (phi + np.deg2rad(deg)) % (2 * np.pi)

            look_up_angle = np.clip(-phi, self.pitch_bounds[0], self.pitch_bounds[1])
            quat = ss["rgb"].rotation * quat_from_angle_axis(
                look_up_angle, habitat_sim.geo.RIGHT
            )

            new_states.append(
                AgentState(
                    position=agent_state.position,
                    rotation=agent_state.rotation,
                    sensor_states={
                        k: SixDOFPose(position=p.position, rotation=quat)
                        for k, p in ss.items()
                    },
                )
            )

        return new_states

    def sample_poses(self, obj: SemanticObject) -> List[AgentState]:
        return self.sample_camera_poses(self.sample_agent_poses_radially(obj.aabb.center), obj)


class Map:
    def __init__(self, env) -> None:
        self.env = env
        self.reset()

    def reset(self):
        self.traj = []
        self.init_top_down_map()

    @property
    def agent_position(self):
        return self.env.sim.get_agent_state().position
    
    def init_top_down_map(self, map_resolution=1024) -> np.ndarray:
        # 初始化地图
        self.base_top_down_map = habitat_maps.get_topdown_map(
            self.env.sim.pathfinder,
            self.agent_position[1],
            map_resolution
        )

    def update_top_down_map(self, map_height, points=[], colors=[]) -> np.ndarray:
        """
            map_height: 地图的高度，等比例缩放
            points: 需要在地图上绘制的点, 每个点为 [x, y, z]
            colors: 对应点的颜色, 每个颜色为 (r, g, b)
        """
        env = self.env
        top_down_map = self.base_top_down_map.copy()

        # 加上视野
        map_config = env.task.measurements.measures['top_down_map']._config
        fog_of_war_mask = np.zeros_like(top_down_map)
        info_top_down_map = update_map(env, top_down_map, fog_of_war_mask, map_config)
        fog_of_war_mask = info_top_down_map['fog_of_war_mask']

        # 加上agent
        top_down_map = colorize_draw_agent_and_fit_to_height(info_top_down_map, map_height)

        # 绘制物体
        for point, color in zip(points, colors):
            top_down_map = draw_object_on_topdown_map(env.sim, top_down_map, [point], color)

        # 更新
        self.traj.append(self.agent_position)
        self.top_down_map = top_down_map
        return top_down_map

    def draw_points_on_map(self, landmark_pos, goal_pos, gt_traj):
        env = self.env
        top_down_map = self.top_down_map

        topdown_map_with_objects = draw_object_on_topdown_map(env.sim, top_down_map, landmark_pos, color=(255,0,0))
        topdown_map_with_objects = draw_object_on_topdown_map(env.sim, topdown_map_with_objects, [goal_pos], color=(0,255,0))
        topdown_map_with_traj = draw_object_on_topdown_map(env.sim, topdown_map_with_objects, self.traj, color=(0,0,255))
        topdown_map_with_traj = draw_object_on_topdown_map(env.sim, topdown_map_with_traj, gt_traj, color=(0,0,0))

        self.top_down_map = topdown_map_with_traj
        return topdown_map_with_traj

    def add_caption(self, top_down_map, captions):
        for caption in captions:
            top_down_map = append_text_to_image(top_down_map, caption, font_size=0.8)
        return top_down_map


def render_frame(env, obs:Dict, map:Map, texts:List[str]):
    """ 左边rgb，右边topdown_map，下边text"""
    episode = env.current_episode
    landmark_pos = [obj['position'] for obj in episode.objs[:-1]]
    goal_pos = episode.objs[-1]['position']
    gt_traj = [] # TODO

    # 画图
    map.update_top_down_map(obs['rgb'].shape[0])
    top_down_map = map.draw_points_on_map(landmark_pos, goal_pos, gt_traj)
    
    # 拼接
    frame = np.concatenate((obs['rgb'], top_down_map), axis=1)
    frame = map.add_caption(frame, texts)

    # resize
    if frame.shape[0] > 1000 or frame.shape[1] > 1000:
        frame = cv2.resize(frame, (frame.shape[1]//2, frame.shape[0]//2))
    
    return frame

def render_audio(env):
    binaural_rir = np.transpose(np.array(env.sim.get_sensor_observations()["audio_sensor"]))
    render_audio = impulse_response_to_sound(binaural_rir, env.sim.source_sound)
    sr = env.sim.sampling_rate
    return render_audio, sr