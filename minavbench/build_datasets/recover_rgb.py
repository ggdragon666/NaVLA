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
from habitat_sim.utils.common import quat_from_angle_axis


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


def generate_trajectories(env, base_dir="", num_episodes_per_scene=1, args=None):
    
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

    num_episodes = num_episodes_per_scene
    
    for idx in tqdm(range(num_episodes)):
        # observations = env.reset()
        save_dir = os.path.join(base_dir, f'{scene_id}/{idx}/rgb1')
        episode_dir = os.path.join(base_dir, f'{scene_id}/{idx}/episode.json')
        
        os.makedirs(save_dir, exist_ok=True)

        if not os.path.exists(episode_dir):
            continue

        with open(episode_dir, 'r') as f:
            episode_info = json.load(f)
        start_position=episode_info["start_position"]
        start_rotation=episode_info["start_rotation"]

        image=env.sim.get_observations_at(  ## get best views of final object
                        start_position, start_rotation, False
                    )['rgb']
        cv2.imwrite(save_dir+f'/{0}.png',cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        steps = episode_info["steps"]

        for i, step in enumerate(steps):
            position=step["position"]
            rotation=step["rotation"]

            image=env.sim.get_observations_at(  ## get best views of final object
                            position, rotation, False
                        )['rgb']
            cv2.imwrite(save_dir+f'/{i+1}.png',cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        
        total_episodes += 1
        # save_trajectory(poses, actions, objects, args.save_targets, video_dir, "{}_{}".format(scene_id, episode_id))

    print("Total episodes: {}".format(total_episodes))

    print("\n\nEpisode success: {}".format({k: v / total_episodes for k, v in total_success.items()}))
    print("SPL: {} / {}".format(spl, total_episodes))
    print("SoftSPL: {} / {}".format(softspl, total_episodes))
    print("Success: {} / {}".format(total_success, total_episodes))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config/tasks/visualization_v0.2.3.yaml")
    parser.add_argument("--data", type=str, default="data/datasets/goat_bench/v1/{split}/{split}.json.gz")
    parser.add_argument("--split", type=str, default="tmp")
    parser.add_argument("--base_dir", type=str, default="data/datasets/minavbench/episodes")
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--scenes_allowed", nargs='+', default=['*']) # 4ok3usBNeis, 5cdEh9F2hJL
    parser.add_argument("--visualization_targets", nargs='+', default=['rgb', 'depth', 'semantic', 'top_down_map'])
    parser.add_argument("--save_targets", nargs='+', default=['poses', 'actions', 'objects'])
    parser.add_argument("--with_audio", action="store_true", default=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--num_workers", type=int, default=1)
    args = parser.parse_args()
    args.data = args.data.format(split=args.split)

    if args.scenes_allowed == ['*']:
        args.scenes_allowed = os.listdir(args.base_dir)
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
    # init_audio_sensor_and_source(env,args)
    generate_trajectories(env, base_dir=args.base_dir, num_episodes_per_scene=args.num_episodes, args=args)
    for _ in tqdm(range(n-1)):
        env._episode_from_iter_on_reset=True
        env.reset()
        # init_audio_sensor_and_source(env,args)
        generate_trajectories(env, base_dir=args.base_dir, num_episodes_per_scene=args.num_episodes, args=args)

if __name__ == "__main__":

    import time
    start = time.time()
    main()
    total_time = time.time() - start
    print(total_time)
    print("Total time: {}m {}s".format(int(total_time // 60), int(total_time % 60)))
