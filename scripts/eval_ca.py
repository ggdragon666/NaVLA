from ast import Dict
import json
from collections import deque
import numpy as np
from habitat import Env
from habitat.core.agent import Agent
from habitat.utils.geometry_utils import quaternion_to_list
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from tqdm import tqdm, trange
import os
import re
import glob
import torch
import cv2
import imageio
from io import BytesIO
import base64
from PIL import Image
from minavbench.build_datasets.utils import images_to_video
from minavbench.build_datasets.habitat_utils import Map, id2action, render_frame, render_audio, images_to_video_with_audio

import sys

sys.path.append('minavbench/third_party/minav-bench/minav_bench/task')
from environments import MinavRLEnv

sys.path.append('model/baselines/CA-Nav-code')
from vlnce_baselines.ca_nav import ZeroShotVlnEvaluatorMPBench

def evaluate_agent(config, process_id, dataset, model_path, result_path, require_map, policy, args) -> None:
 
    task_env = MinavRLEnv(config.habitat, dataset) # 只需要它的reset()
    env = task_env._env

    if policy == 'ca':
        agent = canav_Agent(env, model_path, result_path, require_map=require_map, debug=args.debug, args=args, config=config)
    else:
        raise NotImplementedError(f"Policy {policy} is not implemented")

    agent.eval(args.split_id, process_id)

    fns = glob.glob(config.CHECKPOINT_FOLDER + '/stats_ep_ckpt_*.json')
    summary = {}
    for fn in fns:
        with open(fn, 'r') as f:
            summary.update(json.load(f))
    with open(config.CHECKPOINT_FOLDER + '/all_ep_ckpt.json', 'w') as f:
        json.dump(summary, f)
    summary_metrics = {
        "steps_taken": [],
        "distance_to_goal": [],
        "success": [],
        "oracle_success": [],
        "path_length": [],
        "spl": [],
        "ndtw": [],
        "sdtw": [],
        "failed": [],
    }
    for epid, metric in summary.items():
        for k, v in metric.items():
            summary_metrics[k].append(v)
    print(f"Total {len(summary)} episodes. {len(summary_metrics['failed'])} episodes failed")
    del summary_metrics['failed']
    for k, v in summary_metrics.items():
        summary_metrics[k] = np.mean(v)
    print(summary_metrics)
    with open(config.CHECKPOINT_FOLDER + '/stats_ckpt_val_unseen.json', 'w') as f:
        json.dump(summary_metrics, f, indent=2)

class canav_Agent():
    def __init__(self, env, model_path, result_path, require_map=True, debug=True, oracle_stop=False, success_distance=3.0, args=None, config=None):
        print("Initialize CA-Nav")
        self.env = env
        self.config = config
        self.map = Map(env)
        self.result_path = result_path
        self.require_map = require_map
        self.oracle_stop = oracle_stop
        self.dist_threshold_to_stop = success_distance
        self.args = args
        os.makedirs(self.result_path, exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "log"), exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "video"), exist_ok=True)

        # if not debug:
        self.load_model()
        print("Initialization Complete")

        self.prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on observations, reason and answer in short with three parts.\n1. State which landmark or the final target you need to find currently.\n2. Reason the direction of that object relative to your current position.\n3. Plan your next eight actions as a list of action_id, like [1, 1, 2, 2, 1, 1, 2, 1]. A \n\nAction mapping: {{\"1\": \"Move forward 0.25 meters\", \"2\": \"Turn left 30 degrees\", \"3\": \"Turn right 30 degrees\", \"4\": \"Found current landmark\", \"0\": \"Reached final target and stop\"}}\n\nNote: Predict action 0 once you are confident that the final target has been reached or is very close.\n\n<p>Instruction: {instruction}</p>\n\nCurrent observations:"

        self.rgb_list = [] # rgb history (type: List[PIL.Image])
        self.topdown_map_list = []
    
    def load_model(self):
        self.model = ZeroShotVlnEvaluatorMPBench(self.config)

    def stats(self):
        return {
            "steps": self.time_step,
            "random_steps": self.random_steps,
            "llm_failed_num": self.llm_failed_num,
            "thoughts": self.thoughts,
            "actions": self.actions,
            "poses": self.poses,
        }
    
    def eval(self, split_id, process_id):
        os.makedirs(self.config.RESULTS_DIR, exist_ok=True)
        os.makedirs(self.config.EVAL_CKPT_PATH_DIR, exist_ok=True)
        self.model.eval(self.env, self.config, split_id, process_id)