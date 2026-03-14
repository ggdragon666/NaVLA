import sys
from tracemalloc import start
sys.path.append('third_party/goat-bench')
from goat_bench.dataset import goat_dataset
import torch.multiprocessing as mp
import argparse
import os
from collections import defaultdict
import imageio.v2 as imageio
import habitat
import habitat_sim
import librosa
import numpy as np
from habitat import get_config, logger
from habitat.config import read_write
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from habitat.utils.visualizations.utils import (
    append_text_to_image,
    images_to_video,
    observations_to_image,
)
from habitat.utils.visualizations import maps
from numpy import ndarray
from tqdm import tqdm
from utils import *

from goat_bench.config import (
    ClipObjectGoalSensorConfig,
    GoatDistanceToGoalConfig,
    GoatDistanceToGoalRewardConfig,
    GoatSoftSPLConfig,
    GoatSPLConfig,
    GoatSuccessConfig,
    GoatTopDownMapConfig,
)
from goat_bench.dataset import goat_dataset, ovon_dataset
from PIL import Image
from scipy.io import wavfile
import json
import gzip
import random
import habitat.utils.visualizations.maps as habitat_maps
import cv2
from habitat_sim.utils.common import quat_from_angle_axis, quat_from_two_vectors
import glob

def convert_semantic_object_to_mp3d_rgb(semantic_obs):
    semantic_img = Image.new("P", (semantic_obs.shape[1], semantic_obs.shape[0]))
    semantic_img.putpalette(d3_40_colors_rgb.flatten())
    semantic_img.putdata((semantic_obs.flatten() % 40).astype(np.uint8))
    semantic_img = semantic_img.convert("RGB")
    return np.array(semantic_img)

def convert_semantic_object_to_hm3d_rgb(semantic_obs, id2obj):
    height, width, _ = semantic_obs.shape
    rgb_data = np.zeros((height, width, 3), dtype=np.uint8)

    # for i in range(height):
    #     for j in range(width):
    #         obj_id = semantic_obs[i, j, 0]
    #         rgb_data[i, j] = id2obj.get(obj_id, {'color': [0, 0, 0]})['color']

    # much faster than the above code
    obj_ids = semantic_obs[:, :, 0]
    unique_obj_ids = np.unique(obj_ids)  # each object instance id
    for obj_id in unique_obj_ids:
        if obj_id in id2obj:
            mask = obj_ids == obj_id
            rgb_data[mask] = id2obj[obj_id]['color']
    # print("Time: {}, {}".format(time_1, time_2))
    return rgb_data

def make_videos(observations_list, output_dir, id):
    images_to_video(observations_list[0], output_dir=output_dir, video_name=id)

def get_nearest_goal(episode, env):  ## 当前goal的最近viewpoint
    min_dist = 1000.0
    sim = env.sim

    goals = episode.goals[env.task.active_subtask_idx]

    return goals[0]['position'], goals[0]['view_points'][0]['agent_state']['position'], goals[0]['view_points'][0]['agent_state']['rotation']
    
    # viewpoint_position = None
    # viewpoint_rotation = None
    # goal_position = None

    # agent_position = sim.get_agent_state().position
    # for goal in goals:
    #     # for goal in goal_obj:
    #     for view_point in goal["view_points"]:
    #         position = view_point["agent_state"]["position"]

    #         dist = sim.geodesic_distance(agent_position, position)
    #         if min_dist > dist:
    #             min_dist = dist
    #             viewpoint_position = position
    #             viewpoint_rotation = view_point["agent_state"]["rotation"]
    #             goal_position = goal["position"]
    #     break ## only the first goal
    # return goal_position, viewpoint_position, viewpoint_rotation

def make_config(config_path, args):
    config = get_config(config_path)
    with read_write(config):
        config.habitat.dataset.split = args.split
        config.habitat.dataset.scenes_dir = "data/scene_datasets/"
        config.habitat.dataset.content_scenes = args.scenes_allowed if type(args.scenes_allowed) == list else [args.scenes_allowed]
        config.habitat.dataset.data_path = args.data
        # config.habitat.simulator.habitat_sim_v0.allow_sliding = True

        # del config.habitat.task.lab_sensors["objectgoal_sensor"]
        config.habitat.task.measurements.distance_to_goal = (
            GoatDistanceToGoalConfig()
        )
        del config.habitat.task.measurements["soft_spl"]
        # del config.habitat.task.measurements["distance_to_goal_reward"]
        config.habitat.task.measurements.success = GoatSuccessConfig()
        config.habitat.task.measurements.spl = GoatSPLConfig()
        config.habitat.task.measurements.soft_spl = GoatSoftSPLConfig()
        # config.habitat.task.measurements.top_down_map = GoatTopDownMapConfig() ## 要可视化topdownmap就必须用重载后的topdownmap类
        # config.habitat.task.measurements.top_down_map.draw_shortest_path = True
        print(config.habitat.task.measurements)
        # del config.habitat.task.measurements["distance_to_goal_reward"]
        config.habitat.task.measurements[
            "goat_distance_to_goal_reward"
        ] = GoatDistanceToGoalRewardConfig()
        config.habitat.task.measurements.success.success_distance = 0.25

        image_cache = config.habitat.task.lab_sensors.goat_goal_sensor.image_cache.replace('train', args.split)
        language_cache = config.habitat.task.lab_sensors.goat_goal_sensor.language_cache.replace('train', args.split)
        config.habitat.task.lab_sensors.goat_goal_sensor.image_cache = image_cache
        config.habitat.task.lab_sensors.goat_goal_sensor.language_cache = language_cache

        dump_config('tmp/config_audio_example.yaml', config)
    return config

def init_audio_sensor_and_source(env, args):
    # 1. Set up the simulator
    # env.reset() #?
    sim = env.sim

    backend_cfg = sim.config.sim_cfg
    backend_cfg.scene_id = env.current_episode.scene_id
    backend_cfg.scene_dataset_config_file = "data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json"
    backend_cfg.load_semantic_mesh = True
    backend_cfg.enable_physics = False

    # 2. Add Acoustic configuration
    audio_sensor_spec = habitat_sim.AudioSensorSpec()
    audio_sensor_spec.uuid = "audio_sensor"
    audio_sensor_spec.enableMaterials = True # make sure _semantic.ply file is in the scene folder
    audio_sensor_spec.channelLayout.channelType  = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Binaural
    audio_sensor_spec.channelLayout.channelCount = 2
    audio_sensor_spec.position = [0.0, 1.5, 0.0]
    audio_sensor_spec.acousticsConfig.sampleRate = args.sample_rate # 每秒采样次数
    audio_sensor_spec.acousticsConfig.indirect = True #?

    # 3. Set audio sensor and source position
    if "audio_sensor" not in sim.get_agent(0)._sensors:
        sim.add_sensor(audio_sensor_spec)

def add_audio_sensor_and_source(env, source_position):
    audio_sensor = env.sim.get_agent(0)._sensors["audio_sensor"] # 调试，再看看能不能通过config添加
    audio_sensor.setAudioSourceTransform(np.array(source_position)) ## 声源位置
    audio_sensor.setAudioMaterialsJSON("data/mp3d_material_config.json") ## 声源材料，可选

def visualize(env, observations, info, text=None, save_dir=None, step=None):
    rgb_image = observations["rgb"] # TODO: 从observations里拿到RGB
    top_down_map = maps.colorize_draw_agent_and_fit_to_height(info["top_down_map"], rgb_image.shape[0])
    frame_rgbmap = np.concatenate((rgb_image, top_down_map), axis=1)
    frame = frame_rgbmap

    frame = append_text_to_image(frame, text)
    image = Image.fromarray(frame)
    if save_dir:
        image.save(os.path.join(save_dir, "current_observation.png"))

    return image

def quaternion_to_axis_angle(quaternion):
    x, y, z, w = quaternion.x, quaternion.y, quaternion.z, quaternion.w
    # 确保四元数是单位四元数
    norm = np.sqrt(w**2 + x**2 + y**2 + z**2)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm

    # 计算旋转角度
    theta = 2 * np.arccos(w)
    if theta < 1e-6:  # 角度接近 0 时
        return (1.0, 0.0, 0.0), 0.0

    # 计算旋转轴
    sin_half_theta = np.sqrt(1 - w**2)
    v_x = x / sin_half_theta
    v_y = y / sin_half_theta
    v_z = z / sin_half_theta

    return (v_x, v_y, v_z), theta

def save_trajectory(poses, actions, objects, save_set, save_dir, id):
    # save into trajectory.json, the key is id
    trajectory = {
        "poses": [(pose[0].tolist(), pose[1].components.tolist()) for pose in poses],
        "actions": actions,
        "objects": objects
    }
    trajectory = {k: v for k, v in trajectory.items() if k in save_set}

    trajectory_file = os.path.join(save_dir, "trajectory.json")
    # read and update
    if os.path.exists(trajectory_file):
        with open(trajectory_file, "r") as f:
            data = json.load(f)
    else:
        data = {}

    # write
    data[id] = trajectory
    with open(trajectory_file, "w") as f:
        json.dump(data, f, indent=4)

def is_on_same_floor(height_1, height_2, ceiling_height=0.5):
    return abs(height_1 - height_2) <= ceiling_height

def randomize_agent_position(env):
    # 获取导航网格信息
    sim = env.sim
    navmesh_positions = sim.pathfinder.get_random_navigable_point()
    if navmesh_positions is not None:
        # 设置智能体位置和朝向
        random_position = navmesh_positions
        random_yaw = np.random.uniform(-np.pi, np.pi)  # 随机朝向
        #初始化旋转
        # 通过 yaw 生成四元数
        random_rotation = quat_from_angle_axis(random_yaw, axis=np.array([0, 1, 0]))

    return random_position, random_rotation

def initialize_list(n):
    """
    为object赋予模态
    """
    # Ensure 0 is included at most once
    has_zero = True  # Decide whether to include 0
    values = [1, 2, 3] * (n - has_zero)  # Generate pool excluding 0
    if has_zero:
        values.append(0)  # Add 0 to the pool

    # Randomly shuffle to create the final list
    random_list = random.sample(values, n)
    return random_list

def save_video(env, poses, save_dir):
    # vis_list=[]

    for idx, pose in enumerate(poses):
        position = pose[0]
        angle = pose[1]
        viewpoint_rotation=quat_from_angle_axis(angle, axis=np.array([0, 1, 0]))
        image=env.sim.get_observations_at(  ## get best views of final object
                        position, viewpoint_rotation, False
                    )['rgb']
        cv2.imwrite(save_dir+f'/{idx}.png',cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        # vis_list.append(env.sim.get_observations_at(  ## get best views of final object
        #                 position, viewpoint_rotation, False
        #             )['rgb'])
        
    # imageio.mimsave(save_dir+'/obs.mp4', vis_list, fps=1)

def colorize_draw_agent_and_fit_to_height(
    topdown_map_info, output_height: int
):
    r"""Given the output of the TopDownMap measure, colorizes the map, draws the agent,
    and fits to a desired output height

    :param topdown_map_info: The output of the TopDownMap measure
    :param output_height: The desired output height
    """
    top_down_map = topdown_map_info["map"]
    top_down_map = maps.colorize_topdown_map(
        top_down_map, topdown_map_info["fog_of_war_mask"]
    )
    map_agent_pos = topdown_map_info["agent_map_coord"]
    top_down_map = maps.draw_agent(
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

def get_top_down_map(env, rgb, topdown_map):
    from habitat_utils import update_map
    #画图可视化
    ## TODO: 把下面这些放到for循环的一个step里，每个step得到一个frame，然后最后保存成视频
    # recolor_map = np.array(
    #     [[255, 255, 255], [128, 128, 128], [0, 0, 0]], dtype=np.uint8
    # )
    # topdown_map = recolor_map[topdown_map]
    # observations = new_observations[-1]
    # rgb = rgb  # TODO: 这样拿到的'rgb'是黑的？改
    # env.task.measurements.measures['top_down_map'].update_metric(None, 0)
    # info = env.get_metrics() # 没用
    map_config = env.task.measurements.measures['top_down_map']._config
    fog_of_war_mask = np.zeros_like(topdown_map) # TODO: 这个要放for循环前面
    info_top_down_map = update_map(env, topdown_map, fog_of_war_mask, map_config)
    fog_of_war_mask = info_top_down_map['fog_of_war_mask']
    topdown_map = colorize_draw_agent_and_fit_to_height(info_top_down_map, rgb.shape[0])

    return topdown_map

def get_obs(env, semantic_id, top_down_map, semantic_img):
    semantic_img = np.where(semantic_img == semantic_id, 1, 0)
    top_down_map=get_top_down_map(env,env.sim.get_sensor_observations()['rgb'],top_down_map)
    return top_down_map, semantic_img

EPS_ARRAY = np.array([1e-8, 0.0, 1e-8])
def face_object(object_position: np.array, point: ndarray):
    """force agent to face the object horizontally, no camera movement vertically"""
    cam_normal = (object_position - point) + EPS_ARRAY
    cam_normal[1] = 0
    cam_normal = cam_normal / np.linalg.norm(cam_normal)
    return quat_from_two_vectors(habitat_sim.geo.FRONT, cam_normal)

def generate_trajectories(env, video_dir="", num_episodes_per_scene=1, args=None):
    def make_action(env, action): ## for debug
        """0: stop, 1: move_forward, 2: turn_left, 3: turn_right, 4: look_up, 5: look_down, 6: subtask_stop"""
        observations = env.step(action)
        info = env.get_metrics()
        visualize(env, observations, info, video_dir, [], args.visualization_targets)

    def load_object_annotation(env):
        annotation_file = env._current_episode.scene_id.replace(".basis.glb", ".semantic.txt")
        id2obj = {}
        color2id = {}
        with open(annotation_file, 'r') as file:
            lines = file.readlines()[1:]  # 忽略第一行"HM3D Semantic Annotations"
            for line in lines:
                elements = line.strip().split(',')
                obj_id, color_hex, category, floor = int(elements[0]), elements[1], elements[2][1:-1], int(elements[3])
                color_rgb = [int(color_hex[i:i+2], 16) for i in (0, 2, 4)] # hex to rgb

                id2obj[obj_id] = {
                    'color': color_rgb,
                    'category': category,
                    'floor': floor
                }
                color2id[tuple(color_rgb)] = obj_id
        return id2obj, color2id

    def normalize_audio(audio_data, target_dBFS=-14.0):
        rms = np.sqrt(np.mean(audio_data**2)) # Calculate the RMS of the audio
    
        if rms == 0:  # Avoid division by zero in case of a completely silent audio
            return audio_data
        
        current_dBFS = 20 * np.log10(rms) # Convert RMS to dBFS
        gain_dB = target_dBFS - current_dBFS # Calculate the required gain in dB
        gain_linear = 10 ** (gain_dB / 20) # Convert gain from dB to linear scale
        normalized_audio = audio_data * gain_linear # Apply the gain to the audio data
        return normalized_audio
    
    def load_source_sound(sound_file):
        source_sound, sr = librosa.load(sound_file, sr=args.sample_rate)
        source_sound = normalize_audio(source_sound)
        return source_sound
    
    os.makedirs(video_dir, exist_ok=True)
    
    goal_radius = 0.25
    spl = defaultdict(float)
    softspl = defaultdict(float)
    total_success = defaultdict(float)
    total_episodes = 0.0
    scene_id = env._current_episode.scene_id.split("/")[-1].split(".")[0]

    logger.info("Total episodes: {}".format(len(env.episodes)))


    episode = env.current_episode
    # episode_id = episode.episode_id
    scene_id = episode.scene_id.split("/")[-1].split(".")[0]

    #获取场景中目标文件
    with gzip.open(f'data/datasets/minavbench/scene_annotations/{scene_id}_lang.json.gz', 'rt') as f:
        objects=json.load(f)
    num_episodes = num_episodes_per_scene
    #有描述的物体
    descript_objects = []
    nodescript_objects_pose = []
    for k,v in objects.items():
        if v['lang_desc']:
            descript_objects.append({k:v})
        else:
            nodescript_objects_pose.append(v['position'])
    follower = ShortestPathFollower(env._sim, goal_radius, False)
    
    for idx in tqdm(range(num_episodes)):
        # observations = env.reset()
        save_dir = f'minavbench/data/datasets/val_seen/{scene_id}/{idx}'
        os.makedirs(save_dir, exist_ok=True)

        #获取目标位置
        goal=random.choice(descript_objects)
        goal_object_name=next(iter(goal))  # 获取顶层第一个键
        goal_position = goal[goal_object_name].get('position')
        goal_position_near = env.sim.pathfinder.snap_point(goal_position)
        #获取随机初始化位置
        distance=0
        cnt=0
        while distance < 5 or distance==np.inf or not isonsamefloor:
            agent_position, agent_rotation = randomize_agent_position(env)
            distance = env.sim.geodesic_distance(agent_position, goal_position_near)
            isonsamefloor = is_on_same_floor(agent_position[1], goal_position_near[1])
            cnt+=1
            if cnt>100:
                goal=random.choice(descript_objects)
                goal_object_name=next(iter(goal))  # 获取顶层第一个键
                goal_position = goal[goal_object_name].get('position')
                goal_position_near = env.sim.pathfinder.snap_point(goal_position)
                cnt=0
                distance=0

        # if cnt>100:
        #     continue
        
        # _, viewpoint_position, viewpoint_rotation = get_nearest_goal(episode, env)
        env.sim.set_agent_state(position=agent_position, rotation=agent_rotation)
    
        steps = 0
        actions = []
        poses = []
        observations = []


        #获取起点到终点轨迹
        while True and steps<100:
            best_action = follower.get_next_action(goal_position)
            if best_action == 0:
                break
            #执行动作
            observations.append(env.sim.step(best_action))
            if best_action==1:
                poses.append((env.sim.get_agent_state().position, env.sim.get_agent_state().rotation))
            actions.append(best_action)

            steps += 1
        
        #限制最大步数
        if steps == 100:
            continue
        
        descripted_objects_pose=[]
        for obj in descript_objects:
            obj_object_name=next(iter(obj))  # 获取顶层第一个键
            obj_position = obj[obj_object_name].get('position')
            if is_on_same_floor(poses[0][0][1], env.sim.pathfinder.snap_point(obj_position)[1]):
                descripted_objects_pose.append(obj_position)


        n=len(poses)
        objs=[]
        obj_positions=[agent_position]
        i=5
        while(i<=n-5):
            if len(objs)>=4:
                break

            pose=poses[i]
            for obj in descript_objects:
                obj_object_name=next(iter(obj))  # 获取顶层第一个键
                obj_position = obj[obj_object_name].get('position')
                if (obj_position[0]-pose[0][0])**2+(obj_position[2]-pose[0][2])**2 < 1 and (obj_position[0]-obj_positions[-1][0])**2+(obj_position[2]-obj_positions[-1][2])**2 > 1 and is_on_same_floor(poses[0][0][1], env.sim.pathfinder.snap_point(obj_position)[1]):
                    objs.append(obj)
                    obj_positions.append(obj_position)
                    i+=5
                    break
            
            i+=1

        objs.append(goal)
        #随机赋予模态 0 audio 1 image 2 text 3 obj
        random_model = initialize_list(len(objs))
        audio_idx = random_model.index(0) if 0 in random_model else None
        # audio_idx=-1
        
        if audio_idx is not None:
            obj_object_name=next(iter(objs[audio_idx]))
            source_position = objs[audio_idx][obj_object_name]['position']
            audio_sources = glob.glob('data/datasets/minavbench/audio/{}/*'.format(objs[audio_idx][obj_object_name]['object_category']))

            if audio_sources:              
                audio_source = random.choice(audio_sources)
                source_sound=load_source_sound(audio_source)
                #添加新的声源
                add_audio_sensor_and_source(env, source_position)
            else:
                random_model[audio_idx] = random.choice([1,2,3])
                audio_idx=None

        
        #重新最短路径规划
        new_observations = []
        new_poses = []
        save_poses=[]
        new_actions = []
        binaural_rirs=[]
        env.sim.set_agent_state(position=agent_position, rotation=agent_rotation)

        #初始位置
        topdown_map = habitat_maps.get_topdown_map(env.sim.pathfinder, agent_position[1])
        obs=env.sim.get_sensor_observations()
        new_observations.append({'rgb':obs['rgb'][...,:3],'depth':obs['depth']})
        semantic_id = int(next(iter(objs[0])).split('_')[-1])
        semantic_img=obs['semantic']
        top_down_map, semantic_img = get_obs(env, semantic_id, topdown_map, semantic_img)
        new_observations[-1]["top_down_map"]=top_down_map
        new_observations[-1]["semantic"]=semantic_img
        new_observations[-1]["stage"]=0
        if audio_idx is not None:
            binaural_rir = np.transpose(np.array(env.sim.get_sensor_observations()["audio_sensor"]))
            binaural_rirs.append(binaural_rir)
            render_audio = impulse_response_to_sound(binaural_rir, source_sound)
            new_observations[-1]['audio']=render_audio

        obj_positions.append(goal_position)
        save_poses.append([env.sim.get_agent_state().position.tolist(), quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[0][1]*quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[1]])

        #二次规划
        steps=0
        for idx, j in enumerate(obj_positions[1:]):
            while True and steps<100: ## TODO: 记录steps，>100 就break
                best_action = follower.get_next_action(j)
                if best_action == 0:
                    #面向obj
                    quaternion=face_object(j, env.sim.get_agent_state().position)
                    angle=quaternion_to_axis_angle(quaternion)[0][1]*quaternion_to_axis_angle(quaternion)[1]
                    agent_angle=quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[0][1]*quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[1]
                    delta=(angle-agent_angle)
                    if delta > 3.14:
                        delta-=6.28
                    elif delta <-3.14:
                        delta+=6.28

                    if delta<0:
                        delta=-delta
                        n=delta//(30/180*3.14)
                        best_action=3
                    else:
                        n=delta//(30/180*3.14)
                        best_action=2
                    
                    #转向
                    for _ in range(int(n)):
                        env.sim.step(best_action)
                        obs=env.sim.get_sensor_observations()
                        new_observations.append({'rgb':obs['rgb'][...,:3],'depth':obs['depth']})
                        semantic_id = int(next(iter(objs[idx])).split('_')[-1])
                        semantic_img=obs['semantic']
                        audio_sensor=obs['audio_sensor']
                        top_down_map, semantic_img = get_obs(env, semantic_id, topdown_map, semantic_img)
                        new_observations[-1]["top_down_map"]=top_down_map
                        new_observations[-1]["semantic"]=semantic_img
                        new_observations[-1]["stage"]=idx

                        save_poses.append([env.sim.get_agent_state().position.tolist(), quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[1]*quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[0][1]])
                        new_actions.append(best_action)

                        steps+=1
                        
                        if audio_idx is not None:
                            binaural_rir = np.transpose(np.array(audio_sensor))
                            binaural_rirs.append(binaural_rir)
                            render_audio = impulse_response_to_sound(binaural_rir, source_sound)
                            new_observations[-1]['audio']=render_audio

                    new_actions.append(0)
                    if audio_idx is not None:
                        binaural_rirs.append(binaural_rirs[-1])
                        new_observations.append({'rgb':new_observations[-1]['rgb'],'depth':new_observations[-1]['depth'],"semantic":new_observations[-1]['semantic'],"audio":new_observations[-1]['audio'],"top_down_map":new_observations[-1]['top_down_map'],"stage":idx})
                    else:
                        new_observations.append({'rgb':new_observations[-1]['rgb'],'depth':new_observations[-1]['depth'],"semantic":new_observations[-1]['semantic'],"top_down_map":new_observations[-1]['top_down_map'],"stage":idx})
                    save_poses.append([env.sim.get_agent_state().position.tolist(), quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[1]*quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[0][1]])
                    break
                #执行动作
                env.sim.step(best_action)
                obs=env.sim.get_sensor_observations()
                new_observations.append({'rgb':obs['rgb'][...,:3],'depth':obs['depth']})
                semantic_id = int(next(iter(objs[idx])).split('_')[-1])
                semantic_img=obs['semantic']
                audio_sensor=obs['audio_sensor']
                top_down_map, semantic_img = get_obs(env, semantic_id, topdown_map, semantic_img)
                new_observations[-1]["top_down_map"]=top_down_map
                new_observations[-1]["semantic"]=semantic_img
                new_observations[-1]["stage"]=idx
                
                if audio_idx is not None:
                    binaural_rir = np.transpose(np.array(audio_sensor))
                    binaural_rirs.append(binaural_rir)
                    render_audio = impulse_response_to_sound(binaural_rir, source_sound)
                    new_observations[-1]['audio']=render_audio

                if best_action==1:
                    new_poses.append((env.sim.get_agent_state().position, env.sim.get_agent_state().rotation))
                save_poses.append([env.sim.get_agent_state().position.tolist(), quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[1]*quaternion_to_axis_angle(env.sim.get_agent_state().rotation)[0][1]])
                new_actions.append(best_action)

                steps+=1
        
        if steps==100:
            continue


        #保存数据
        # cv2.imwrite(save_dir+'/topdownmap.png', topdown_map_with_traj)
        with open(save_dir+'/action.json', "w") as file:
            json.dump(new_actions, file)

        if audio_idx is not None:
            info_dict={'modality_info':random_model,'geodesic_distance_1':distance,"audio_source":audio_source}
        else:
            info_dict={'modality_info':random_model,'geodesic_distance_1':distance}
        with open(save_dir+'/info.json', "w") as file:
            json.dump(info_dict, file)

        objs.append(goal)
        with open(save_dir+'/objects.json', "w") as file:
            json.dump(objs, file)

        with open(save_dir+'/pose.json', "w") as file:
            json.dump(save_poses, file)
        

        # height, width = new_observations[0]['rgb'].shape[:2]
        # fps=1
        # fourcc = cv2.VideoWriter_fourcc(*'mp4v')  
        # out = cv2.VideoWriter(save_dir+'/obs.mp4', fourcc, fps, (width, height))

        vis_list=[]
        audio_list=[]
            
        for step, obs in enumerate(new_observations):
            # rgb=cv2.cvtColor(obs['rgb'], cv2.COLOR_BGR2RGB)
            # topdown_map=cv2.cvtColor(obs['top_down_map'], cv2.COLOR_BGR2RGB)
            rgb=obs['rgb']
            topdown_map=obs['top_down_map']
            mask = obs['semantic']
            recolor_map = np.array(
                [[0, 0, 0], [255, 255, 255]], dtype=np.uint8
            )
            mask = recolor_map[mask]

            # 在地图上绘制物体
            topdown_map_with_objects = draw_object_on_topdown_map(env.sim, topdown_map, descripted_objects_pose, color=(255,255,0))
            topdown_map_with_objects = draw_object_on_topdown_map(env.sim, topdown_map_with_objects, obj_positions, color=(255,0,0))
            topdown_map_with_objects = draw_object_on_topdown_map(env.sim, topdown_map_with_objects, [goal_position], color=(0,255,0))
            # topdown_map_with_objects = draw_object_on_topdown_map(env.sim, topdown_map_with_objects, nodescript_objects_pose, color=(126,126,126))
            topdown_map_with_objects = draw_object_on_topdown_map(env.sim, topdown_map_with_objects, [goal_position_near], color=(0,255,255))
            topdown_map_with_traj = draw_object_on_topdown_map(env.sim, topdown_map_with_objects, poses, color=(0,0,255)) # gt traj 1

            topdown_map_with_traj = draw_object_on_topdown_map(env.sim, topdown_map_with_traj, new_poses, color=(0,0,0)) # gt traj 2
            
            text = f"Instruction: step:{step},stage:{obs['stage']}" # TODO: xxx替换成Instruction。最好能加上当前的stage、step信息
            frame = np.concatenate((rgb, mask, topdown_map_with_traj), axis=1)
            frame = append_text_to_image(frame, text) ## TODO：有一点点丑，点的大小可以再调下
            ## TODO: 到这里，上面的放for循环里

            vis_list.append(frame)
            if audio_idx is not None:
                audio_list.append(obs['audio'])
        
        try:
            if audio_list:
                np.save(save_dir+'/audio.npy', np.array(binaural_rirs, dtype=object))
                images_to_video_with_audio(vis_list, save_dir, "obs", audio_list, args.sample_rate, fps=1)
            else:
                imageio.mimsave(save_dir+'/obs.mp4', vis_list, fps=1)
        except Exception as e:
            # 获取错误信息并添加换行符
            with open("error.txt", "a") as error_file:
                error_file.write(f"发生错误：{str(e)}\n")  # 每条错误写入新的一行
        total_episodes += 1
        # save_trajectory(poses, actions, objects, args.save_targets, video_dir, "{}_{}".format(scene_id, episode_id))

    print("Total episodes: {}".format(total_episodes))

    print("\n\nEpisode success: {}".format({k: v / total_episodes for k, v in total_success.items()}))
    print("SPL: {} / {}".format(spl, total_episodes))
    print("SoftSPL: {} / {}".format(softspl, total_episodes))
    print("Success: {} / {}".format(total_success, total_episodes))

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
        cv2.circle(topdown_map, (start_point[1], start_point[0]), radius=5, color=color, thickness=-1)

    return topdown_map

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config/tasks/visualization_v0.2.3.yaml")
    parser.add_argument("--data", type=str, default="data/datasets/goat_bench/v1/{split}/{split}.json.gz")
    parser.add_argument("--split", type=str, default="val_seen")
    parser.add_argument("--video-dir", type=str, default="tmp/visualization")
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--scenes_allowed", nargs='+', default=[
'h1zeeAwLh9Z', 'zt1RVoi7PcG', '7MXmsvcQjpJ', 'k1cupFYWXJ6', 'Dd4bFSTQ8gi', 'LT9Jq6dN3Ea', '6s7QHgap2fW', 'DYehNKdT76V', 'mv2HUxq3B53', 'Nfvxx8J5NCo', 'a8BtkwhxdRV', '4ok3usBNeis', 'svBbv1Pavdk', 'y9hTuugGdiq', 'CrMo8WxCyVb', 'QaLdnwvtxbs', 'BAbdmeyTvMZ', 'cvZr5TUy5C5', 'yr17PDCnDDW', 'TEEsavR23oF', 'MHPLjHsuG27', 'bCPU9suPUw9', 'bxsVRursffK', 'p53SfW6mjZe', 'VBzV5z6i1WS', 'HY1NcmCgn3n', '5cdEh9F2hJL', 'GLAQ4DNUx5U', 'q5QZSEeHe5g', 'XB4GS9ShBRE', 'q3zU7Yy5E5s', 'eF36g7L6Z9M', 'qyAac8rV8Zk', 'mL8ThkuaVTM', 'wcojb4TFT35'
]) # 4ok3usBNeis, 5cdEh9F2hJL
    parser.add_argument("--visualization_targets", nargs='+', default=['rgb', 'depth', 'semantic', 'top_down_map'])
    parser.add_argument("--save_targets", nargs='+', default=['poses', 'actions', 'objects'])
    parser.add_argument("--with_audio", action="store_true", default=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    args = parser.parse_args()
    args.data = args.data.format(split=args.split)

    mp.set_start_method('spawn', force=True)
    num_worker=35
    scenes_allowed=args.scenes_allowed
    n=len(args.scenes_allowed)
    stride=n//num_worker
    processes=[]
    for rank in range(num_worker):  # 4个进程
        # config.habitat.simulator.habitat_sim_v0.gpu_device_id=rank
        if rank==num_worker-1:
            args.scenes_allowed=scenes_allowed[stride*rank:]
        else:
            args.scenes_allowed=scenes_allowed[stride*rank:stride*(rank+1)]
        config = make_config(args.config_path, args)
        p = mp.Process(target=process, args=(args, config))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

def process(args,config):
    print(args.scenes_allowed)
    env = habitat.Env(config=config)
    # source_position = [9.03487, -0.16393, 1.0757]
    # add_audio_sensor_and_source(env, source_position, args)
    n=len(env.episodes)
    init_audio_sensor_and_source(env,args)
    generate_trajectories(env, video_dir=args.video_dir, num_episodes_per_scene=args.num_episodes, args=args)
    # for _ in range(n-1):
    #     env._episode_from_iter_on_reset=True
    #     env.reset()
    #     init_audio_sensor_and_source(env,args)
    #     generate_trajectories(env, video_dir=args.video_dir, num_episodes_per_scene=args.num_episodes, args=args)

if __name__ == "__main__":

    import time
    start = time.time()
    main()
    total_time = time.time() - start
    print(total_time)
    print("Total time: {}m {}s".format(int(total_time // 60), int(total_time % 60)))