import sys
from tracemalloc import start
sys.path.append('third_party/goat-bench')
from goat_bench.dataset import goat_dataset

import argparse
import os
from collections import defaultdict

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

def add_audio_sensor_and_source(env, source_position, args):
    # 1. Set up the simulator
    # env.reset() #?
    sim = env.sim

    backend_cfg = sim.config.sim_cfg
    backend_cfg.scene_id = "data/scene_datasets/hm3d/val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb"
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
    sim.add_sensor(audio_sensor_spec)
    audio_sensor = sim.get_agent(0)._sensors["audio_sensor"] # 调试，再看看能不能通过config添加
    audio_sensor.setAudioSourceTransform(np.array(source_position)) ## 声源位置
    audio_sensor.setAudioMaterialsJSON("data/mp3d_material_config.json") ## 声源材料，可选

def visualize(env, observations, info, save_dir, obs_list, visualization_set, subtask_steps=None, steps=None, id2obj=None, save_audio=False, source_sound=None):
    current_active_subtask = env.task.active_subtask_idx
    episode = env.current_episode
    if current_active_subtask >= len(episode.tasks):
        return

    current_task = episode.tasks[current_active_subtask]
    current_goal = episode.goals[current_active_subtask]

    # observations_vis = {k: v for k, v in observations.items() if k in visualization_set}
    # info_vis = {k: v for k, v in info.items() if k in visualization_set}
    # frame = observations_to_image(observations_vis, info_vis)

    ## 1. 保存image
    # rgb + map
    frame_rgbmap = observations_to_image({"rgb": observations["rgb"]}, {"top_down_map": info["top_down_map"]})
    # depth + semantic
    frame_depth = observations_to_image({"depth": observations["depth"]}, dict())
    frame_sem = convert_semantic_object_to_mp3d_rgb(observations["semantic"]) if not id2obj else convert_semantic_object_to_hm3d_rgb(observations["semantic"], id2obj)
    frame_depthsem = np.concatenate([frame_depth, frame_sem], axis=1)
    # frame_depthsem = observations_to_image({k: observations[k] for k in ['depth', 'semantic']}, dict())

    # 2×2图片，rgb和map在上面，depth和semantic在下面
    max_width = max(frame_rgbmap.shape[1], frame_depthsem.shape[1])     # 获取较大的宽度并填充
    frame_rgbmap_padded = np.pad(frame_rgbmap, ((0, 0), (0, max_width - frame_rgbmap.shape[1]), (0, 0)), mode='constant')
    frame_depthsem_padded = np.pad(frame_depthsem, ((0, 0), (0, max_width - frame_depthsem.shape[1]), (0, 0)), mode='constant')
    frame = np.concatenate(
        (
            frame_rgbmap_padded,
            frame_depthsem_padded
        ), 
        axis=0
    )

    text = ""
    subtask_type = current_task[1]
    if subtask_type == "image":
        text = f"{current_task[0]} - {current_task[1]}"
    else:
        goal_detail = current_goal[0]["object_category"] if subtask_type == "object" else current_goal[0]["lang_desc"]
        text = f'{current_task[0]} - {current_task[1]} - "{goal_detail}"'
    if subtask_steps is not None and steps is not None:
        text = f"{text} (Steps: {subtask_steps}/{steps}/{env._config.environment.max_episode_steps})"
    frame = append_text_to_image(
        frame,
        f"Goal ({current_active_subtask+1}/{len(episode.tasks)}): {text}",
    )
    image = Image.fromarray(frame)
    image.save(os.path.join(save_dir, "current_observation.png"))

    ## 2.保存audio
    binaural_rir = np.transpose(np.array(env.sim.get_sensor_observations()["audio_sensor"]))
    render_audio = impulse_response_to_sound(binaural_rir, source_sound)
    wavfile.write(os.path.join(save_dir, "audio.wav"), 16000, render_audio.T)
    obs_list.append((frame, render_audio))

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
    
    def load_source_sound(sound_file):
        source_sound, sr = librosa.load(sound_file, sr=args.sample_rate)
        return source_sound
    
    os.makedirs(video_dir, exist_ok=True)
    
    goal_radius = 0.25
    spl = defaultdict(float)
    softspl = defaultdict(float)
    total_success = defaultdict(float)
    total_episodes = 0.0
    scene_id = env._current_episode.scene_id.split("/")[-1].split(".")[0]

    logger.info("Total episodes: {}".format(len(env.episodes)))
    num_episodes = max(len(env.episodes), num_episodes_per_scene)
    for i in tqdm(range(num_episodes)):
        # episode_id = episode_id % num_episodes_per_scene ## 每个scene里的episode_id
        follower = ShortestPathFollower(env._sim, goal_radius, False)
        observations = env.reset()
        id2obj, color2id = load_object_annotation(env)
        source_sound = load_source_sound("tmp/Clock.wav")

        episode = env.current_episode
        episode_id = episode.episode_id
        scene_id = episode.scene_id.split("/")[-1].split(".")[0]

        goal_position, viewpoint_position, viewpoint_rotation = get_nearest_goal(episode, env)
        if goal_position is None:
            continue
        
        info = {}
        obs_list = []
        success = 0
        steps_per_subtask = []
        steps = 0
        active_subtask_idx = env.task.active_subtask_idx
        actions = []
        poses = []
        objects = []
        logger.info("Subtask start {}".format(active_subtask_idx,))

        while not env.episode_over:
            goal_position, viewpoint_position, viewpoint_rotation = get_nearest_goal(episode, env)
            ## 1. 获取下一个动作，由于objnav_explorer代码缺失，follower得到的动作只有[0-5]，所以还要动作6（subtask_stop) → https://github.com/naokiyokoyama/ovon?tab=readme-ov-file#getting-started
            best_action = follower.get_next_action(viewpoint_position)
            if (
                "distance_to_goal" in info.keys()
                and info["distance_to_goal"]["distance_to_target"] < 0.1
                and best_action != HabitatSimActions.stop
            ):                                                       ## 没停，但离子任务目标距离足够近
                best_action = HabitatSimActions.subtask_stop

            if (
                env.task.active_subtask_idx < len(episode.tasks)
                and best_action == HabitatSimActions.stop
            ):                                                       ## 停在子任务目标前
                best_action = HabitatSimActions.subtask_stop

            pre_metrics = env.get_metrics()

            if best_action == 6:
                logger.info(
                    "Step {} - action({}) - subtask({})".format(
                        steps, best_action, env.task.active_subtask_idx
                    )
                )

            ## 2. 执行
            observations = env.step(best_action)
            steps_per_subtask.append(best_action)
            poses.append((env.sim.get_agent_state().position, env.sim.get_agent_state().rotation))
            subtask_steps = len(steps_per_subtask)

            info = env.get_metrics()

            if active_subtask_idx != env.task.active_subtask_idx:
                active_subtask_idx = env.task.active_subtask_idx
                logger.info(
                    "Subtask stop {} - {} - {} - {} - {} - {}\n".format(
                        best_action,
                        pre_metrics["distance_to_goal"],
                        info["distance_to_goal"],
                        env.task.active_subtask_idx,
                        len(episode.tasks),
                        steps_per_subtask,
                        # observations["objnav_explorer"],
                    )
                )
                actions.append(steps_per_subtask)
                steps_per_subtask = []
                env.task.measurements.measures['top_down_map'].update_subgoal(episode, env.sim.get_agent_state().position, active_subtask_idx)
                # env.task.measurements.measures['top_down_map'].draw_n_th_shortest_path( ## draw shortest path to the next goal
                #     episode, env.sim.get_agent_state().position, active_subtask_idx
                # )

            ## 3. 记录当前episode信息，并可视化
            if best_action == HabitatSimActions.stop:
                position = env.sim.get_agent_state().position
                observations = env.sim.get_observations_at(  ## get best views of final object
                    position, viewpoint_rotation, False
                )
            # print("Action: {}, Reward: {}".format(best_action, info["goat_distance_to_goal_reward"]))
            success = info["success"]
            steps += 1
            
            ## 4. 可视化
            visualize(env, observations, info, video_dir, obs_list, args.visualization_targets, subtask_steps, steps, id2obj, args.with_audio, source_sound)


        ## 4. 更新episode信息
        for k, v in success.items():
            if isinstance(v, list):
                continue
            total_success[k] += v

        for k, v in info["spl"].items():
            if isinstance(v, list):
                continue
            spl[k] += v

        for k, v in info["soft_spl"].items():
            softspl[k] += v

        # spl += info["spl"]
        total_episodes += 1

        # obs_list的每个obs都填充成成一样的（最大的）shape
        vis_list = [obs[0] for obs in obs_list]
        audio_list = [obs[1] for obs in obs_list]
        vis_max_height = max([vis.shape[0] for vis in vis_list])
        vis_max_width = max([vis.shape[1] for vis in vis_list])
        vis_list = [np.pad(vis, ((0, vis_max_height - vis.shape[0]), (0, vis_max_width - vis.shape[1]), (0, 0)), mode='constant') for vis in vis_list]
        images_to_video_with_audio(vis_list, video_dir, "{}_{}_audio".format(scene_id, episode_id), audio_list, args.sample_rate)
        save_trajectory(poses, actions, objects, args.save_targets, video_dir, "{}_{}".format(scene_id, episode_id))

    print("Total episodes: {}".format(total_episodes))

    print("\n\nEpisode success: {}".format({k: v / total_episodes for k, v in total_success.items()}))
    print("SPL: {} / {}".format(spl, total_episodes))
    print("SoftSPL: {} / {}".format(softspl, total_episodes))
    print("Success: {} / {}".format(total_success, total_episodes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config/tasks/visualization_v0.2.3.yaml")
    parser.add_argument("--data", type=str, default="data/datasets/goat_bench/v1/{split}/{split}.json.gz")
    parser.add_argument("--split", type=str, default="val_seen")
    parser.add_argument("--video-dir", type=str, default="tmp/visualization")
    parser.add_argument("--num-episodes", type=int, default=360)
    parser.add_argument("--scenes_allowed", nargs='+', default=["4ok3usBNeis"]) # 4ok3usBNeis, 5cdEh9F2hJL
    parser.add_argument("--visualization_targets", nargs='+', default=['rgb', 'depth', 'semantic', 'top_down_map'])
    parser.add_argument("--save_targets", nargs='+', default=['poses', 'actions', 'objects'])
    parser.add_argument("--with_audio", action="store_true", default=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    args = parser.parse_args()
    args.data = args.data.format(split=args.split)

    config = make_config(args.config_path, args)

    env = habitat.Env(config=config)

    source_position = [9.03487, -0.16393, 1.0757]
    add_audio_sensor_and_source(env, source_position, args)

    generate_trajectories(env, video_dir=args.video_dir, num_episodes_per_scene=args.num_episodes, args=args)

if __name__ == "__main__":
    import time
    start = time.time()
    main()
    total_time = time.time() - start
    print(total_time)
    print("Total time: {}m {}s".format(int(total_time // 60), int(total_time % 60)))