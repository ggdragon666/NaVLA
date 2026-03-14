#!/usr/bin/env python3

import argparse
import copy
import glob
import os
import os.path as osp
import logging

import torch
import sys
import multiprocessing
import json
import numpy as np
import random

from habitat import get_config
from habitat.config import read_write
from habitat.datasets import make_dataset
from habitat.config.default_structured_configs import register_hydra_plugin
from omegaconf import OmegaConf  # keep this import for print debugging
from typing import List, Optional, Dict

import sys
sys.path.insert(0, './minavbench/third_party/minav-bench')
from minav_bench.dataset import minav_dataset
from minav_bench.config import ClipObjectGoalSensorConfig, HabitatConfigPlugin


def register_plugins():
    register_hydra_plugin(HabitatConfigPlugin)

def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] All seeds set to {seed}")

def main():
    """Builds upon the habitat_baselines.run.main() function to add more flags
    for convenience."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--run-type",
        "-r",
        choices=["train", "eval"],
        required=True,
        help="run type of the experiment (train or eval)",
    )
    parser.add_argument(
        "--exp-config",
        "-e",
        type=str,
        required=True,
        help="path to config yaml containing info about experiment",
    )
    # following come from GOAT
    parser.add_argument(
        "--debug",
        "-d",
        action="store_true",
        help="Saves files to $JUNK directory and ignores resume state.",
    )
    parser.add_argument(
        "--single-env",
        "-s",
        action="store_true",
        help="Sets num_environments=1.",
    )
    # parser.add_argument(
    #     "--debug-datapath",
    #     "-p",
    #     action="store_true",
    #     help="Uses faster-to-load $OVON_DEBUG_DATAPATH episode dataset for "
    #     "debugging.",
    # )
    parser.add_argument(
        "--blind",
        "-b",
        action="store_true",
        help="If set, no cameras will be used.",
    )
    parser.add_argument(
        "--checkpoint-config",
        "-c",
        action="store_true",
        help="If set, checkpoint's config will be used, but overrides WILL be "
        "applied. Does nothing when training; meant for using ckpt config + "
        "overrides for eval.",
    )
    parser.add_argument(
        "--text-goals",
        # "-t",
        action="store_true",
        help="If set, only CLIP text goals will be used for evaluation.",
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="Modify config options from command line",
    )
    # following come from Navid
    parser.add_argument(
        "--split-num",
        type=int,
        required=True,
        help="chunks of evluation"
    )
    parser.add_argument(
        "--split-id",
        type=int,
        required=True,
        help="chunks ID of evluation"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="location of model weights"
    )
    parser.add_argument(
        "--result-path",
        type=str,
        required=True,
        help="location to save results"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=["random", "vla", "vla_oracle_stop", "frontier", "vlm", "ca", 'navid'],
        default="vla",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=0.2
    )
    parser.add_argument(
        "-f",
        "--frames_upbound",
        type=int,
        default=10
    )
    parser.add_argument(
        "--vlm_type",
        type=str,
        choices=["gpt-4o", "gpt-4o-mini", "gemini-1.5-flash", "gemini-1.5-pro", "qwen2_5omni"],
        default="qwen2_5omni",
    )
    parser.add_argument(
        "--split",
        type=str,
        default='val_seen'
    )
    parser.add_argument(
        "--gpus",
        type=list,
        default=[0, 1]
    )
    parser.add_argument(
        "-n",
        "--num_processes",
        type=int,
        default=1
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=100,  # 👈 默认随机种子
        help="random seed for reproducibility"
    )
    args = parser.parse_args()

    # Register custom hydra plugin
    register_plugins()

    config = get_config(args.exp_config, args.opts)

    if args.run_type == "eval" and args.checkpoint_config:
        config = merge_config(config, args.opts)

    with read_write(config):
        edit_config(config, args)

    set_all_seeds(args.seed)

    # print(OmegaConf.to_yaml(config))
    # execute_exp(config, args.run_type)
    level = logging.ERROR
    logging.basicConfig(level=level, format='%(asctime)s, %(levelname)s: %(message)s', datefmt="%Y-%m-%d %H:%M:%S")
    
    dataset = make_dataset(id_dataset=config.habitat.dataset.type, config=config.habitat.dataset) # 提前指定dataset

    dataset = get_splits(dataset, args.split_num)[args.split_id]
    
    if args.num_processes == 1:
        dataset_split = dataset # 分chunk
        if args.policy!="ca":
            from eval import evaluate_agent
            evaluate_agent(config, -1, dataset_split, args.model_path, args.result_path, args.visualize, args.policy, args)
        else:
            from eval_ca import evaluate_agent as evaluate_agent_ca
            evaluate_agent_ca(config, -1, dataset_split, args.model_path, args.result_path, args.visualize, args.policy, args)
    else: # multi process
        multiprocessing.set_start_method('spawn', force=True)
        dataset_splits = get_splits(dataset, args.num_processes)
        process_ids = list(range(args.num_processes))
        worker_args = []
        for process_id in process_ids:
            gpu_id = args.gpus[process_id % len(args.gpus)]
            worker_args.append((config, args, process_id, dataset_splits[process_id], gpu_id))
        with multiprocessing.Pool(processes=args.num_processes) as pool:
            pool.starmap(worker, worker_args)


def worker(config, args, process_id, dataset_split, gpu_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    if args.policy!="ca":
        from eval import evaluate_agent
        evaluate_agent(config, process_id, dataset_split, args.model_path, args.result_path, args.visualize, args.policy, args)
    else:
        from eval_ca import evaluate_agent as evaluate_agent_ca
        evaluate_agent_ca(config, process_id, dataset_split, args.model_path, args.result_path, args.visualize, args.policy, args)


def get_splits(
    dataset,
    num_splits: int,
    episodes_per_split: Optional[int] = None,
    remove_unused_episodes: bool = False,
    collate_scene_ids: bool = True,
    sort_by_episode_id: bool = False,
    allow_uneven_splits: bool = False,
) -> List["Dataset"]:

    new_datasets = []

    if episodes_per_split is not None:
        stride = episodes_per_split
    else:
        stride = dataset.num_episodes // num_splits
    split_lengths = [stride] * num_splits
    if dataset.num_episodes % num_splits != 0:
        for i in range(dataset.num_episodes % num_splits):
            split_lengths[i] += 1
    num_episodes = sum(split_lengths)

    rand_items = [i for i in range(dataset.num_episodes)]
    if collate_scene_ids:
        scene_ids: Dict[str, List[int]] = {}
        for rand_ind in rand_items:
            scene = dataset.episodes[rand_ind].scene_id
            if scene not in scene_ids:
                scene_ids[scene] = []
            scene_ids[scene].append(rand_ind)
        rand_items = []
        list(map(rand_items.extend, scene_ids.values()))
    ep_ind = 0
    new_episodes = []
    for nn in range(num_splits):
        new_dataset = copy.copy(dataset)  # Creates a shallow copy
        new_dataset.episodes = []
        new_datasets.append(new_dataset)
        for _ii in range(split_lengths[nn]):
            new_dataset.episodes.append(dataset.episodes[rand_items[ep_ind]])
            ep_ind += 1
        if sort_by_episode_id:
            new_dataset.episodes.sort(key=lambda ep: ep.episode_id)
        new_episodes.extend(new_dataset.episodes)
    if remove_unused_episodes:
        dataset.episodes = new_episodes
    return new_datasets


def merge_config(config, opts):
    """There might be a better way to do this with Hydra... do I know it? No.
    1. Locate a checkpoint using the config's eval checkpoint path
    2. Load that checkpoint's config to replicate training config
    3. Save this config to a temporary file
    4. Use the path to the temporary file and the given override opts

    This is the only way to add overrides in eval that also use whatever
    overrides were used in training.
    """
    # 1. Locate a checkpoint using the config
    checkpoint_path = config.habitat_baselines.eval_ckpt_path_dir
    if osp.isdir(checkpoint_path):
        ckpt_files = glob.glob(osp.join(checkpoint_path, "*.pth"))
        assert (
            len(ckpt_files) > 0
        ), f"No checkpoints found in {checkpoint_path}!"
        checkpoint_path = ckpt_files[0]
    elif not osp.isfile(checkpoint_path):
        raise ValueError(f"Checkpoint path {checkpoint_path} is not a file!")

    # 2. Load the config from the checkpoint
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    ckpt_config = ckpt["config"]

    # 3. Save the given config to a temporary file
    randstr = str(torch.randint(0, 100000, (1,)).item())
    tmp_config_path = f"/tmp/ovon_config_{randstr}.yaml"
    OmegaConf.save(ckpt_config, tmp_config_path)

    # 4. Use the path to the temporary file as the config path and use the
    # given opts to override the config
    config = get_config(tmp_config_path, opts)
    os.remove(tmp_config_path)

    # Set load_resume_state_config to False so we don't load the checkpoint's
    # config again and lose the overrides
    with read_write(config):
        config.habitat_baselines.load_resume_state_config = False

    return config


def edit_config(config, args):
    if args.debug:
        # Only load one scene for faster debugging
        config.habitat.dataset.content_scenes = ["1S7LAXRdDqK"] # 1UnKg1rAb8A

    # Remove all cameras if running blind (e.g., evaluating frontier explorer)
    if args.blind:
        for k in ["depth_sensor", "rgb_sensor"]:
            if k in config.habitat.simulator.agents.main_agent.sim_sensors:
                config.habitat.simulator.agents.main_agent.sim_sensors.pop(k)
        from habitat.config.default_structured_configs import (
            HabitatSimDepthSensorConfig,
        )

        # Camera required to load in a scene; use dummy 1x1 depth camera
        config.habitat.simulator.agents.main_agent.sim_sensors.update(
            {"depth_sensor": HabitatSimDepthSensorConfig(height=1, width=1)}
        )
        if hasattr(config.habitat_baselines.rl.policy, "obs_transforms"):
            config.habitat_baselines.rl.policy.obs_transforms = {}

    if (
        args.text_goals
        and args.run_type == "eval"
        and hasattr(config.habitat.task.lab_sensors, "clip_imagegoal_sensor")
    ):
        config.habitat.task.lab_sensors.pop("clip_imagegoal_sensor")
        if hasattr(
            config.habitat.task.lab_sensors, "clip_goal_selector_sensor"
        ):
            config.habitat.task.lab_sensors.pop("clip_goal_selector_sensor")
        if not hasattr(
            config.habitat.task.lab_sensors, "clip_objectgoal_sensor"
        ):
            config.habitat.task.lab_sensors.update(
                {"clip_objectgoal_sensor": ClipObjectGoalSensorConfig()}
            )

    if args.run_type == "train":
        for measure_name in ["frontier_exploration_map", "top_down_map"]:
            if hasattr(config.habitat.task.measurements, measure_name):
                print(
                    f"[run.py]: Removing {measure_name} measurement from config"
                    f" to expedite training."
                )
                config.habitat.task.measurements.pop(measure_name)

    config.habitat.dataset.split = args.split
    config.habitat.seed = args.seed
    config.habitat.simulator.seed = args.seed


if __name__ == "__main__":
    main()
