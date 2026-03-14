import sys
from save_episode_info import make_config
from tracemalloc import start
import torch.multiprocessing as mp
import argparse
import os
from collections import defaultdict
import habitat
import numpy as np
from habitat import logger
from tqdm import tqdm
from utils import *

import json
import cv2
import habitat_sim
from habitat_sim.utils.common import quat_from_angle_axis

def add_audio_sensor(env, args):
    sim = env.sim
    if "audio_sensor" in sim._sensors:
        return

    # Add Acoustic configuration
    audio_sensor_spec = habitat_sim.AudioSensorSpec()
    audio_sensor_spec.uuid = "audio_sensor"
    audio_sensor_spec.enableMaterials = True # make sure _semantic.ply file is in the scene folder
    audio_sensor_spec.channelLayout.channelType  = habitat_sim.sensor.RLRAudioPropagationChannelLayoutType.Binaural
    audio_sensor_spec.channelLayout.channelCount = 2
    audio_sensor_spec.position = [0.0, 1.5, 0.0]
    audio_sensor_spec.acousticsConfig.sampleRate = args.sample_rate # 每秒采样次数
    audio_sensor_spec.acousticsConfig.indirect = True #?

    # 3. Set audio sensor
    sim.add_sensor(audio_sensor_spec)

def remove_audio_sensor(env):
    sim = env.sim
    sensor_uuid = 'audio_sensor'
    if sensor_uuid not in sim._sensors:
        return
    
    agent = sim.get_agent(0)
    del sim._sensors[sensor_uuid]
    habitat_sim.bindings.SensorFactory.delete_subtree_sensor(agent.scene_node, sensor_uuid)
    del agent._sensors[sensor_uuid]
    agent.agent_config.sensor_specifications = [
        s
        for s in agent.agent_config.sensor_specifications
        if s.uuid != sensor_uuid
    ]

def get_audio_source(episode_info):
    """从episode.json中看是否有audio-goal, 有就返回audio_source的位置"""
    for goal in episode_info["goals"]:
        if goal["modality"] == "audio":
            audio_source = goal["position"]
            return audio_source
    return None

def set_audio_source(env, source_position):
    audio_sensor = env.sim.get_agent(0)._sensors["audio_sensor"]
    audio_sensor.setAudioSourceTransform(np.array(source_position))
    audio_sensor.setAudioMaterialsJSON("data/mp3d_material_config.json")

def get_and_save_obs(env, position, rotation, rgb_save_path, audio_save_path, save_rgb=True, save_audio=True):
    obs = env.sim.get_observations_at(position, rotation, True)
    if save_rgb:
        cv2.imwrite(rgb_save_path, cv2.cvtColor(obs['rgb'], cv2.COLOR_BGR2RGB))
    if save_audio and "audio_sensor" in env.sim._sensors:
        binaural_rir = np.transpose(np.array(env.sim.get_sensor_observations()["audio_sensor"]))
        np.save(audio_save_path, binaural_rir)

def generate_trajectories(env, base_dir="", num_episodes_per_scene=1, args=None):
    spl = defaultdict(float)
    softspl = defaultdict(float)
    total_success = defaultdict(float)
    total_episodes = 0.0
    scene_id = env._current_episode.scene_id.split("/")[-1].split(".")[0]

    logger.info("Total episodes: {}".format(len(env.episodes)))

    episode = env.current_episode
    # episode_id = episode.episode_id
    scene_id = episode.scene_id.split("/")[-1].split(".")[0]

    num_episodes = num_episodes_per_scene
    
    for idx in tqdm(range(num_episodes)):
        # 文件、目录
        episode_dir = os.path.join(base_dir, scene_id, str(idx))
        rgb_save_dir = os.path.join(episode_dir, 'rgb')
        audio_save_dir = os.path.join(episode_dir, 'audio_1')
        episode_file = os.path.join(episode_dir, 'episode.json')

        if not os.path.exists(episode_file):
            continue
        os.makedirs(episode_dir, exist_ok=True)
        os.makedirs(rgb_save_dir, exist_ok=True)
        os.makedirs(audio_save_dir, exist_ok=True)

        # episode信息
        episode_info = json.load(open(episode_file, 'r'))
        start_position=episode_info["start_position"]
        start_rotation=episode_info["start_rotation"]
        steps = episode_info["steps"]

        # 设置audio
        audio_source = get_audio_source(episode_info)
        if audio_source is not None:
            add_audio_sensor(env, args)
            set_audio_source(env, audio_source)
        else:
            remove_audio_sensor(env)

        # 初始观测
        get_and_save_obs(env, start_position, start_rotation, os.path.join(rgb_save_dir, '0.png'), os.path.join(audio_save_dir, '0.npy'), args.save_rgb, args.save_audio)
        
        # 每一步观测
        for i, step in enumerate(steps):
            position = step["position"]
            rotation = step["rotation"]
            rgb_save_path = os.path.join(rgb_save_dir, f'{i+1}.png')
            audio_save_path = os.path.join(audio_save_dir, f'{i+1}.npy')
            get_and_save_obs(env, position, rotation, rgb_save_path, audio_save_path, args.save_rgb, args.save_audio)
        
        total_episodes += 1

    print("\nTotal episodes: {}".format(total_episodes))
    print("Episode success: {}".format({k: v / total_episodes for k, v in total_success.items()}))
    print("SPL: {} / {}".format(spl, total_episodes))
    print("SoftSPL: {} / {}".format(softspl, total_episodes))
    print("Success: {} / {}".format(total_success, total_episodes))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config/tasks/visualization_v0.2.3.yaml")
    parser.add_argument("--data", type=str, default="data/datasets/goat_bench/v1/{split}/{split}.json.gz")
    parser.add_argument("--split", type=str, default="tmp") # 包含了所有scene，每个scene一个episode
    parser.add_argument("--base_dir", type=str, default="data/datasets/minavbench/val") # 
    parser.add_argument("--num_episodes", type=int, default=100) # 
    parser.add_argument("--scenes_allowed", nargs='+', default=['*']) # 4ok3usBNeis, 5cdEh9F2hJL
    parser.add_argument("--save_rgb", action="store_true", default=True) # 
    parser.add_argument("--save_audio", action="store_true", default=True) 
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--num_workers", type=int, default=13) #
    args = parser.parse_args()
    args.data = args.data.format(split=args.split)

    if args.scenes_allowed == ['*']:
        args.scenes_allowed = sorted(os.listdir(args.base_dir))

    # process(args, make_config(args.config_path, args)) # debug

    mp.set_start_method('spawn', force=True)
    num_worker=args.num_workers
    scenes_allowed=args.scenes_allowed
    n=len(args.scenes_allowed)
    stride=n//num_worker
    processes=[]
    for rank in range(num_worker):  # 4个进程
        # config.habitat.simulator.habitat_sim_v0.gpu_device_id=rank
        if rank==num_worker-1:
            args.scenes_allowed=scenes_allowed[stride*rank:]
        else:
            args.scenes_allowed=scenes_allowed[stride*rank: stride*(rank+1)]
        config = make_config(args.config_path, args)
        p = mp.Process(target=process, args=(args, config))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

def process(args, config):
    print(args.scenes_allowed)
    env = habitat.Env(config=config)
    n = len(args.scenes_allowed)
    generate_trajectories(env, base_dir=args.base_dir, num_episodes_per_scene=args.num_episodes, args=args)
    for _ in tqdm(range(n-1)):
        env._episode_from_iter_on_reset=True
        env.reset()
        generate_trajectories(env, base_dir=args.base_dir, num_episodes_per_scene=args.num_episodes, args=args)

if __name__ == "__main__":

    import time
    start = time.time()
    main()
    total_time = time.time() - start
    print(total_time)
    print("Total time: {}m {}s".format(int(total_time // 60), int(total_time % 60)))
