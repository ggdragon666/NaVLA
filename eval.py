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
import random
import imageio
import time
import soundfile as sf
from io import BytesIO
import base64
from fastdtw import fastdtw
from typing import Union, List
from PIL import Image
from minavbench.build_datasets.utils import images_to_video
from minavbench.build_datasets.habitat_utils import Map, id2action, render_frame, render_audio, images_to_video_with_audio

import sys
sys.path.append('model/NaVLA')
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria
from llava.eval.inference import *

sys.path.append('minavbench/third_party/minav-bench/minav_bench/task')
from environments import MinavRLEnv


def evaluate_agent(config, split_id, dataset, model_path, result_path, require_map, policy, args) -> None:
 
    task_env = MinavRLEnv(config.habitat, dataset) # 只需要它的reset()
    env = task_env._env

    if policy == "vla":
        agent = navla_Agent(env, model_path, result_path, require_map=require_map, debug=args.debug, args=args)
    elif policy == "vla_oracle_stop":
        agent = navla_Agent(env, model_path, result_path, require_map=require_map, debug=args.debug, oracle_stop=True, args=args)
    elif policy == "random":
        agent = random_Agent(env, result_path)
    elif policy == 'oracle':
        agent = oracle_Agent(env, result_path)
    elif policy == 'vlm':
        agent = vlm_Agent(env, model_path, result_path, require_map=require_map, debug=args.debug, args=args)
    elif policy == 'navid':
        agent = NaVid_Agent(env, model_path, result_path, require_map)
    else:
        raise NotImplementedError(f"Policy {policy} is not implemented")

    num_episodes = len(env.episodes)
    video_dir = os.path.join(result_path, "video")
    log_dir = os.path.join(result_path, "log")

    # all_episodes = list(env.episodes)
    # env.current_episode = [e for e in all_episodes if 'GsQ' in e.scene_id][4]
    # stats = json.load(open('tmp/eval/eval_agent/log/stats_GsQBY83r3hb_9.json','r'))
    # actions = [a for action in stats['actions'] for a in action]
    # start_obs = task_env.reset()
    # map = Map(env)
    # visualize(env, map, actions, start_obs, output_dir)

    # files = glob.glob(f"{log_dir}/*.json")
    # scene_id = os.path.basename(file).split('.')[0].split('_')[1]
    # episode_id = os.path.basename(file).split('.')[0].split('_')[2]
    if args.visualize:
        for i in tqdm(range(num_episodes)):
            start_obs = task_env.reset()
            map = Map(env)

            scene_id = env.current_episode.scene_id.split('/')[-1].split('.')[0]
            episode_id = env.current_episode.episode_id
            stats_file = glob.glob(os.path.join(log_dir, f"stats_{scene_id}_{episode_id}.json")) + glob.glob(os.path.join(log_dir, f"stats_{scene_id}_{episode_id}_success.json"))
            if len(stats_file) == 0:
                continue
            stats = json.load(open(stats_file[0], 'r'))
            actions = [a for action in stats['actions'] for a in action] if isinstance(stats['actions'][0], list) else stats['actions']
            actions = [a for a in actions if a != 4]
            output_dir = video_dir
            output_name = f"{scene_id}_{episode_id}"
            distance = len([a for a in actions if a == 1]) * 0.25
            output_name += f"step{len(actions)}_dist{distance:.2f}"
            if env.sim.source_sound is not None:
                output_name += "_audio"
            if stats['success'] == 1.0:
                output_dir = os.path.join(video_dir, "success")
                output_name += "_success"
            texts = []
            for step in range(len(actions)):
                text_instr = f"Instruction: {env.current_episode.instruction}"
                text_info = f"Step: {step}  ||  Action: {id2action[actions[step]]}({actions[step]})"
                curr_text = [text_instr, text_info]
                if step//8 < len(stats.get("thoughts", [])):
                    text_cot = stats["thoughts"][step//8]
                    text_cot = f"CoT_{step//8*8}-{step//8*8+8}: {text_cot} || {actions[step//8*8:min(step//8*8+8, len(actions))]}"
                    curr_text.append(text_cot)
                texts.append(curr_text[:])
            texts.append([''])
            visualize(env, map, actions, start_obs, output_dir, output_name, texts=texts)
        return
    
    EARLY_STOP_ROTATION = config.eval.early_stop_rotation
    EARLY_STOP_STEPS = config.eval.early_stop_steps

    
    target_key = {"distance_to_goal", "success", "spl", "soft_spl", "path_length", "oracle_success"}

    count = 0

    all_results = []
    
    pbar = trange(num_episodes, desc=f"{config.eval.identification}-{config.eval.split}-{split_id}-{count}")
    for _ in pbar:
        obs = task_env.reset()
        
        id = f"{env.current_episode.scene_id.split('/')[-1].split('.')[0]}_{env.current_episode.episode_id}"
        if os.path.exists(os.path.join(log_dir, f"stats_{id}.json")) or os.path.exists(os.path.join(log_dir, f"stats_{id}_success.json")):
            print(f"Already evaluated {id}")
            continue
        # obs = env.step({"action": 1})
        # continue
        time_step = 0
        agent.reset()

        continuse_rotation_count = 0
        last_dtg = 999
        actions_buffer = deque()
        start_time = time.time()
        while not env.episode_over:
            
            info = env.get_metrics()

            action = agent.act(obs, info, env.current_episode)
            
            if info["distance_to_goal"] != last_dtg:
                last_dtg = info["distance_to_goal"]
                continuse_rotation_count=0
            else :
                continuse_rotation_count +=1 
            
            if continuse_rotation_count > EARLY_STOP_ROTATION or time_step>EARLY_STOP_STEPS:
                action = {"action": 0}
            
            time_step += 1

            obs = env.step(action)
        
        end_time = time.time()
        info = env.get_metrics()
        result_dict = dict()
        result_dict = {k: info[k] for k in target_key if k in info}
        result_dict["id"] = f"{env.current_episode.scene_id.split('/')[-1].split('.')[0]}_{env.current_episode.episode_id}"
        result_dict["instruction"] = env.current_episode.instruction
        result_dict["time"] = end_time - start_time
        result_dict.update(agent.stats())
        all_results.append(result_dict)

        count+=1

        save_file_name = f"stats_{result_dict['id']}_success.json" if result_dict.get("success",0) == 1.0 else f"stats_{result_dict['id']}.json"
        with open(os.path.join(log_dir, save_file_name), 'w') as f:
            json.dump(result_dict, f, indent=4)

    # statis
    # stats = [sum(k[1:])/len(all_results) for k in zip(*([list(all_results[0].keys())] + [list(r.values()) for r in all_results])) if k[0] in target_key]
    # print([k for k in all_results[0].keys() if k in target_key])
    # print(stats)
    # print({k:v for k, v in zip({k for k in all_results[0].keys() if k in target_key}, stats)})
    summary_metrics = {metric: [] for metric in all_results[0]['metrics']}
    for episode_result in all_results:
        metric = episode_result['metrics']
        for k, v in metric.items():
            summary_metrics[k].append(v)
    for k, v in summary_metrics.items():
        summary_metrics[k] = np.mean(v)
    print(summary_metrics)


def visualize(env, map, actions, start_obs, output_dir, output_name=None, episode=None, start_position=None, start_rotation=None, texts=[]):
    frames, audios = [], []
    def update_obs(obs, step):
        frame = render_frame(env, obs, map, texts[step])
        frames.append(frame)
        if env.sim.source_sound is not None:
            audio, sr = render_audio(env)
            audios.append(audio)

    if episode is not None:
        env.current_episode = episode
    if start_position is not None and start_rotation is not None:
        env.sim.set_agent_state(start_position, start_rotation)
    scene_id = env.current_episode.scene_id.split('/')[-1].split('.')[0]
    episode_id = env.current_episode.episode_id

    update_obs(start_obs, 0)
    for i, action in tqdm(enumerate(actions), desc=f"{scene_id}_{episode_id}"):
        if env.episode_over:
            break
        obs = env.step(action)
        update_obs(obs, i+1)
    
    images_to_video_with_audio(
        images=frames, audios=audios, sr=env.sim.sampling_rate, output_dir=output_dir, fps=5,
        video_name=output_name if output_name else f"{scene_id}_{episode_id}"
    )


class Agent():
    def __init__(self, env, result_path, **kwargs):
        self.env = env
        self.result_path = result_path
        os.makedirs(self.result_path, exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "log"), exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "video"), exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "video", "success"), exist_ok=True)
        self.reset()

    def reset(self) -> None:
        raise NotImplementedError

    def act(self, obs, **kwargs):
        raise NotImplementedError

    def is_goal_reached(self, distance_to_goal):
        return distance_to_goal <= self.dist_threshold_to_stop
    
    def _euclidean_distance(
        self,
        position_a: Union[List[float], np.ndarray],
        position_b: Union[List[float], np.ndarray],
    ) -> float:
        return np.linalg.norm(np.array(position_b) - np.array(position_a), ord=2)
    
    def _calculate_metric(self, info):
        curr_eps = self.env.current_episode
        # gt_path = np.array(self.gt_data[str(ep_id)]['locations']).astype(np.float)
        gt_path = np.array(curr_eps.gt_path['locations']).astype(np.float)
        pred_path = np.array(info['position']['position'])
        distances = np.array(info['position']['distance'])
        gt_length = distances[0]
        # dtw_distance = fastdtw(pred_path, gt_path, dist=NDTW.euclidean_distance)[0]
        dtw_distance = fastdtw(pred_path, gt_path, dist=self._euclidean_distance)[0]
        metric = {}
        metric['steps_taken'] = info['steps_taken']
        metric['distance_to_goal'] = distances[-1]
        metric['success'] = 1. if distances[-1] <= 3. else 0.
        metric['oracle_success'] = 1. if (distances <= 3.).any() else 0.
        metric['path_length'] = float(np.linalg.norm(pred_path[1:] - pred_path[:-1],axis=1).sum())
        # metric['collisions'] = info['collisions']['count'] / len(pred_path)
        metric['spl'] = metric['success'] * gt_length / max(gt_length, metric['path_length'])
        metric['ndtw'] = np.exp(-dtw_distance / (len(gt_path) * 3.))
        metric['sdtw'] = metric['ndtw'] * metric['success']
        return metric

    def stats(self) -> Dict:
        """返回当前episode的统计信息"""
        raise NotImplementedError
    
    @property
    def pose(self):
        position = self.env.sim.get_agent_state().position.tolist()
        rotation = quaternion_to_list(self.env.sim.get_agent_state().rotation)
        return [position, rotation]


class random_Agent(Agent):
    def __init__(self, env, result_path, success_distance=3.0, oracle_stop=False):
        self.env = env
        self.dist_threshold_to_stop = success_distance
        self.oracle_stop = oracle_stop
        self.action_distribution = json.load(open('data/datasets/minavbench/stats_train_episodes_info.json', 'r'))['actions_distribution'] # TODO: 从配置读取
        super().__init__(env, result_path)
    
    def reset(self):
        self.actions = []
        self.poses = []
        self.time_step = 0

    def random_explore(self):
        # choose from 1, 2, 3
        # action = torch.randint(1, 4, (1,1)).item()
        action = np.random.choice([1, 2, 3])
        return action.item()
    
    def random_action_from_distribution(self):
        actions = list(self.action_distribution.keys())
        weights = [self.action_distribution[action] for action in actions]
        while True: # FIXME: tmp. subtask_stop, not implemented
            action = int(random.choices(actions, weights=weights, k=1)[0])
            if action != 4: # FIXME: tmp. subtask_stop, not implemented
                break
        return action

    def act(self, obs, info, current_episode):
        if self.oracle_stop and self.is_goal_reached(info['distance_to_goal']):
            action = 0
        else:
            # action = self.random_explore()
            action = self.random_action_from_distribution()
        self.time_step += 1
        self.actions.append(action)
        self.poses.append(self.pose)
        return {"action": action}

    def stats(self):
        metrics = self._calculate_metric(self.env.get_metrics())
        return {
            "metrics": metrics,
            "steps": self.time_step,
            "actions": self.actions,
            "poses": self.poses,
        }
    

class oracle_Agent(Agent):
    def __init__(self, env, result_path, success_distance=3.0, radius=0.17):
        self.env = env
        self.dist_threshold_to_stop = success_distance
        self.radius = radius
        super().__init__(env, result_path)
    
    def reset(self):
        self.actions = []
        self.poses = []
        self.time_step = 0
        self.follower = ShortestPathFollower(self.env.sim, self.radius, False)

    def random_explore(self):
        # choose from 1, 2, 3
        # action = torch.randint(1, 4, (1,1)).item()
        action = np.random.choice([1, 2, 3])
        return action.item()

    def act(self, obs, info, current_episode):
        action = 1 # TODO: 根据save_episode_info.py里改
        self.time_step += 1
        self.actions.append(action)
        self.poses.append(self.pose)
        return {"action": action}

    def stats(self):
        return {
            "steps": self.time_step,
            "actions": self.actions,
            "poses": self.poses,
        }


class navla_Agent(Agent):
    def __init__(self, env, model_path, result_path, require_map=True, debug=True, oracle_stop=False, success_distance=3.0, args=None):
        print("Initialize navla")
        self.env = env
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
        self.load_vla_model(model_path)
        print("Initialization Complete")
        
        # self.prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on the current observation and historical observations, infer the direction of the landmark or target object relative to your position, and plan your next action.\n <p>Instruction: {instruction}</p>\n <p>Current RGB Observation: <image></p>." # < v5.4
        self.prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on the current observation and historical observations, infer the direction of the landmark or target object relative to your position, and plan your next action.\n <instruction>Instruction: {instruction}</instruction>\n <visual_obs>Current RGB Observation: <image></visual_obs>." # v5.4
        # self.prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on the current observation and historical observations, infer the direction of the landmark or target object relative to your position, and plan your next action.\n <instruction>Instruction: {instruction}</instruction>\n <visual_obs><image></visual_obs>." # v5.5
        # self.prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on observations and historical actions, infer the direction of the landmark or target object relative to your position, and plan your next action.\n <instruction>Instruction: {instruction}</instruction>\n <visual_obs>Current RGB Observation: <image></visual_obs>." # v7.1


        self.rgb_list = [] # rgb history (type: List[PIL.Image])
        self.topdown_map_list = []

        self.reset()


    def reset(self):
        if self.require_map:
            if len(self.topdown_map_list)!=0:
                output_video_path = os.path.join(self.result_path, "video","{}.mp4".format(f"{self.scene_id}_{self.episode_id}"))
                # imageio.mimsave(output_video_path, self.topdown_map_list)
                images_to_video(self.topdown_map_list, output_video_path)

        self.time_step = 0
        self.rgb_list = []
        self.topdown_map_list = []

        self.first_forward = False

        self.thoughts = []
        self.actions = []
        self.llm_failed_num = 0
        self.random_steps = 0
        self.actions_buffer = deque()
        self.map.reset()
        self.poses = [self.pose]


    def load_vla_model(self, model_path):
        # load model
        model_name = get_model_name_from_path(model_path)
        print(f"Loading ckpt from {model_path}")
        self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(model_path, None, model_name, device_map="cuda")

        # set conversation mode
        self.conv_mode = "vla"
        conversation_lib.default_conversation = conversation_lib.conv_templates[self.conv_mode]

        self.image_folder = "data/datasets/minavbench"
        self.video_folder = "data/datasets/minavbench"
        self.audio_folder = "data/datasets/minavbench/audio"
        self.reverb_folder = "data/datasets/minavbench"
        self.data_args = DataArgs(self.image_folder, self.video_folder, self.audio_folder, self.reverb_folder, self.tokenizer, self.image_processor, frames_upbound=self.args.frames_upbound)


    def get_goal_images(self):
        # TODO: move to sensors
        goal_images = []
        for goal in self.current_episode.objs:
            if goal['modality'] != 'image':
                continue
            obj_id = goal['object_id']
            goal_state = goal['modality_info'][0]
            search_txt = f"fc{goal_state['frame_coverage']:.3f}_s{goal_state['clip_score']:.3f}_cs{goal_state['cropped_clip_score']:.3f}"
            image_file = glob.glob(f'data/datasets/minavbench/goal_images/{self.scene_id}/{obj_id}/*{search_txt}.png')[0]
            goal_images.append(Image.open(image_file).convert("RGB"))
        return goal_images


    def prepare_template_data(self, obs):
        """process raw observation to template dict for llm"""

        data = {
            'id': f"{self.scene_id}_{self.episode_id}_{self.time_step//8}",
            'conversations': [{"from": "human", "value": ""}, {"from": "gpt", "value": ""}],
            # 'action': [1,1,1,1,1,1,1,1],
            'image': [],
            'video': [],
            'audio': '',
            'reverb': '',
        }
        if obs['vla_audio'].get('audio', None) is None:
        # if 'audio' in data:
            del data['audio']
            del data['reverb']
        if self.time_step == 0 or self.data_args.frames_upbound == 0:  # at start position, has no history
            del data['video']

        prompt = self.prompt_template.format(instruction=obs['vla_instruction']['text'])
        # prompt = self.prompt_template.format(instruction=obs['vla_instruction'])
        if 'image' in data:
            goal_images = self.get_goal_images()
            curr_rgb = Image.fromarray(obs['rgb']).convert("RGB")
            images = goal_images + [curr_rgb] # 最后一个是obs
            # for i in range(len(images)-1):  # 前面是image-goal
            #     images[i] = os.path.join('goal_images', self.scene_id, images[i])
            data['image'] = images
        if 'audio' in data:
            data['audio'] = obs['vla_audio'].get('audio')
            data['reverb'] = obs['vla_audio'].get('reverb')
            # prompt += "\n <p>Current Audio Observation: <audio></p>."
            prompt += "\n <audio_obs>Current Audio Observation: <audio></audio_obs>." # v5.4
            # prompt += "\n <audio_obs><audio></audio_obs>." # v5.5
        if 'video' in data and self.data_args.frames_upbound != 0:
            data['video'] = self.rgb_list[:]
            # prompt += "\n <p>History Observation: <video></p>."
            prompt += "\n <history_obs>History Observation: <video></history_obs>." # v5.4
            # prompt += "\n <history_obs><video></history_obs>." # v5.5
        # history_action = [a for action in self.actions for a in action] if len(self.actions) != 0 and isinstance(self.actions[0], list) else self.actions
        # prompt += f"\n <history_action>Historical Actions: {history_action}</history_action>."
        data['conversations'][0]['value'] = prompt
        # self.rgb_list.append(curr_rgb)
        return data


    def model_inference(self, list_data_dict, bs=1):
        # prepare data
        unused_args = ["prompts", "sources", "tokens_num"]
        instances = [preprocess_prompt_to_input(list_data_dict, 0, self.data_args)]
        batch_input = preprocess_input_to_batch(instances, self.tokenizer)
        batch_input = convert_data_dtype_device(batch_input, dtype=self.model.dtype, device=self.model.device)
        for arg in unused_args:
            del batch_input[arg]
        
        # forward
        with torch.inference_mode():
            output = self.model.evaluate(**batch_input, do_sample=False, temperature=self.args.temperature, max_new_tokens=200, num_beams=1, use_cache=True)
            output_ids, action_probs = output[0], output[1]

        output_text = self.tokenizer.batch_decode(output_ids, skip_special_tokens=False)[0].strip()
        return output_text, action_probs


    def random_explore(self):
        # choose from 1, 2, 3
        actions = torch.randint(1, 4, (1,1))
        self.random_steps += 1
        return actions
    

    def decode_actions(self, action_probs, do_sample=False):
        bs, action_num, action_dim = action_probs.shape
        if do_sample: # 根据概率采样
            action_probs = action_probs.view(-1, action_dim) # (bs * action_num, action_dim)
            action_probs_min = action_probs.min(dim=1, keepdim=True).values
            action_probs_max = action_probs.max(dim=1, keepdim=True).values
            probs = (action_probs - action_probs_min) / (action_probs_max - action_probs_min)
            actions = torch.multinomial(probs, num_samples=1).squeeze(1)
            actions = actions.view(bs, action_num)
        else:         # 选择概率最大的动作
            actions = torch.argmax(action_probs, dim=-1)
        return actions


    def extract_result(self, output):
        # id: 0-stop, 1 move forward, 2 turn left, 3 turn right
        if "therefore" in output.lower():
            output = output.lower().split("therefore")[1]
            
        if "stop" in output:
            return 0, None
        elif "forward" in output:
            match = re.search(r'-?\d+', output)
            if match is None:
                return None, None
            match = match.group()
            return 1, float(match)
        elif "left" in output:
            match = re.search(r'-?\d+', output)
            if match is None:
                return None, None
            match = match.group()
            return 2, float(match)
        elif "right" in output:
            match = re.search(r'-?\d+', output)
            if match is None:
                return None, None
            match = match.group()
            return 3, float(match)

        return None, None
        
    
    def visualize(self, obs, info, action):
        if not self.require_map:
            return
        episode = self.env.current_episode

        self.map.update_top_down_map(obs['rgb'].shape[0])
        landmark_pos = [obj['position'] for obj in episode.objs[:-1]]
        goal_pos = episode.objs[-1]['position']
        gt_traj = [] # TODO
        top_down_map = self.map.draw_points_on_map(landmark_pos, goal_pos, gt_traj)
        
        # 加caption
        text_instr = f"Instruction: {episode.instruction}"
        text_info = f"Step: {self.time_step}  ||  Action: {id2action[action]}({action})  ||  Distance to goal: {info['distance_to_goal']:.2f} m" 
        texts = [text_instr, text_info]
        if len(self.thoughts) > 0:
            texts.append(f"CoT_{len(self.thoughts)}: {self.thoughts[-1]}")
        # TODO: 加一个stage
        frame = np.concatenate((obs['rgb'], top_down_map), axis=1)
        frame = self.map.add_caption(frame, texts)


        if frame.shape[0] > 1000 or frame.shape[1] > 1000:
            frame = cv2.resize(frame, (frame.shape[1]//2, frame.shape[0]//2))
        self.topdown_map_list.append(frame[:, :, ::-1])


    def act(self, obs, info, current_episode):
        self.current_episode = current_episode
        self.scene_id = current_episode.scene_id.split('/')[-1].split('.')[0]
        self.episode_id = current_episode.episode_id

        if self.oracle_stop and self.is_goal_reached(info['distance_to_goal']):
            action = 0
            self.actions.append([action])
            self.thoughts.append("Oracle Stop!")
        else:
            if len(self.actions_buffer) == 0:
                list_data_dict = [self.prepare_template_data(obs)]
                try_times = 2
                # while try_times > 0:
                #     try:
                #         cot, action_probs = self.model_inference(list_data_dict)
                #         break
                #     except:
                #         print("Error in model inference, retrying...")
                #         self.llm_failed_num += 1
                #         try_times -= 1
                # if try_times > 0:
                cot, action_probs = self.model_inference(list_data_dict)
                if action_probs is not None:
                    actions = self.decode_actions(action_probs) # (bs, action_num)
                else:
                    try:
                        # actions = [self.extract_result(item) for item in cot.split(',')]
                        actions = [self.extract_result(cot)]
                        actions = torch.tensor([[a[0] for a in actions]])
                    except:
                        actions = self.random_explore()
                    # cot = "Error! No response from model"
                print(f"[Episode] {self.episode_id} | [Step] {self.time_step} | [Dist] {info['distance_to_goal']:.2f} | [Action] {[a.item() for a in actions[0]]} | [CoT] {cot[:50]}")
                for action in actions[0]:
                    # if len(self.actions_buffer) == 4: ## tmp chunk(4/8), delete
                    #     break
                    action = action.item()
                    if action == 4: # FIXME: tmp. subtask_stop, not implemented
                        continue
                    if self.oracle_stop and action == 0:
                        continue
                    self.actions_buffer.append(action)
                self.thoughts.append(cot)
                self.actions.append(actions[0].tolist())
                # print(cot)
                # action = actions[0] # debug
            if len(self.actions_buffer) == 0:
                action = self.random_explore()[0][0].item()
                self.random_steps += 1
            else:
                action = self.actions_buffer.popleft()
        
        self.poses.append(self.pose)
        self.rgb_list.append(Image.fromarray(obs['rgb']).convert("RGB"))
        self.time_step += 1
        self.visualize(obs, info, action)

        return {"action": action}


    def stats(self):
        metrics = self._calculate_metric(self.env.get_metrics())
        return {
            "metrics": metrics,
            "steps": self.time_step,
            "random_steps": self.random_steps,
            "llm_failed_num": self.llm_failed_num,
            "thoughts": self.thoughts,
            "actions": self.actions,
            "poses": self.poses,
        }


class vlm_Agent(navla_Agent):
    def __init__(self, env, model_path, result_path, require_map=True, debug=True, oracle_stop=False, success_distance=3.0, args=None):
        print("Initialize vlm")
        self.env = env
        self.map = Map(env)
        self.result_path = result_path
        self.require_map = require_map
        self.oracle_stop = oracle_stop
        self.dist_threshold_to_stop = success_distance
        self.args = args
        self.model_type = args.vlm_type
        os.makedirs(self.result_path, exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "log"), exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "video"), exist_ok=True)

        # if not debug:
        self.load_vlm_model(model_path)
        print("Initialization Complete")

        # self.prompt_template = "Task: The instruction guides you through landmarks to reach the final goal object. Based on observations, reason and answer in short with three parts.\n1. State which landmark or the final target you need to find currently.\n2. Reason the direction of that object relative to your current position.\n3. Plan your next eight actions as a list of moving action_id like [1, 1, 2, 2, 1, 1, 2, 1], or output [0] when you think you have reached the goal object. \n\nAction mapping: {{\"1\": \"Move forward 0.25 meters\", \"2\": \"Turn left 30 degrees\", \"3\": \"Turn right 30 degrees\", \"0\": \"Stop\"}}\n\nNote: You can predict action 0 at any time, but only when you are confident that the final target has been reached or is very close; otherwise, please keep moving.\n\nInstruction: {instruction}\n\n"
        self.prompt_template = "Task: The instruction guides you through landmarks to reach the final goal object. Based on observations, reason and answer in short with three parts.\n1. State which object is the final target that you need to reach.\n2. Reason the direction of that object relative to your current position based on observation.\n3. Plan your next eight actions as a list of moving action_id like [1, 1, 2, 2, 1, 1, 2, 1], or output stop action [0] when you think you have reached the goal object. \n\nAction mapping: {{\"1\": \"Move forward 0.25 meters\", \"2\": \"Turn left 30 degrees\", \"3\": \"Turn right 30 degrees\", \"0\": \"Stop\"}}\n\nNote: You should predict action 0 only when you are confident that the final target has been reached or is very close(within 3 meters); otherwise, please keep moving.\n\nInstruction: {instruction}\n\n"
        # self.prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on observations, reason and answer in short with three parts.\n1. State which landmark or the final target you need to find currently.\n2. Reason the direction of that object relative to your current position.\n3. Plan your next action, choose from {{\"move forward 0.25 meters\", \"turn left 30 degrees\", \"turn right 30 degrees\", \"stop\"}}\n\nNote: Output stop action only when you are confident that the final target has been reached or is very close.\n\nInstruction: {instruction}\n\n"

        self.rgb_list = [] # rgb history (type: List[PIL.Image])
        self.topdown_map_list = []

        self.reset()


    def load_vlm_model(self, model_type, api_key=""):
        from minavbench.build_datasets.lm_utils import GPTPrompt, VlmNavPrompt, GPT, Gemini, Qwen2_5Omni
        prompt_util = VlmNavPrompt()
        if 'gpt' in self.args.vlm_type:
            self.vlm = GPT(model_name='gpt-4o-mini', max_tokens=200, temperature=0.5, api_key='sk-SJ74i4hEpIwbiIImAmk9kBTi9nM7RFwHYKS2DBeIv1nyYbov',  attempts=5, prompt_util=prompt_util)
        elif 'gemini' in self.args.vlm_type:
            self.vlm = Gemini(model_name=self.args.vlm_type, prompt_util=prompt_util)
        elif 'qwen' in self.args.vlm_type:
            self.vlm = Qwen2_5Omni(model_name=self.args.vlm_type, prompt_util=prompt_util)

    def prepare_template_data(self, obs):
        """process raw observation to template dict for llm"""

        data = {
            'id': f"{self.scene_id}_{self.episode_id}_{self.time_step//8}",
            'conversations': [{"from": "human", "value": ""}, {"from": "gpt", "value": ""}],
            # 'action': [1,1,1,1,1,1,1,1],
            'image': [],
            'video': [],
            'audio': '',
            'reverb': '',
        }
        if obs['vla_audio'].get('audio', None) is None:
            del data['audio']
            del data['reverb']
        if self.time_step == 0:  # at start position, has no history
            del data['video']

        prompt = self.prompt_template.format(instruction=obs['vla_instruction']['text'])
        if 'audio' in data:
            data['audio'] = obs['vla_audio'].get('audio')
            data['reverb'] = obs['vla_audio'].get('reverb')
            prompt += "\nCurrent Audio Observation: <audio>."
        if 'image' in data:
            goal_images = self.get_goal_images()
            curr_rgb = Image.fromarray(obs['rgb']).convert("RGB")
            images = goal_images + [curr_rgb] # 最后一个是obs
            # for i in range(len(images)-1):  # 前面是image-goal
            #     images[i] = os.path.join('goal_images', self.scene_id, images[i])
            data['image'] = images
        if 'video' in data:
            data['video'] = self.rgb_list[:]
        prompt += "\nHistory Observation of Last Ten Steps: <image>"
        data['conversations'][0]['value'] = prompt
        # self.rgb_list.append(curr_rgb)
        return data

    def encode_image(self, image, size=224):
        if isinstance(image, str): # image 是文件路径
            image = Image.open(image)
        if isinstance(image, Image.Image): # image 是 PIL.Image
            image = image.resize((size, size))
            buffered = BytesIO()
            image.save(buffered, format="PNG")
            img_data = buffered.getvalue()
        else:
            raise ValueError("Unsupported image type")
        img_base64 = base64.b64encode(img_data).decode("utf-8")
        return img_base64
        
    def encode_audio(self, audio, sample_rate=16000):
        if isinstance(audio, str):  # audio 是文件路径
            with open(audio, 'rb') as audio_file:
                audio_data = audio_file.read()
        elif isinstance(audio, np.ndarray):  # audio 是 numpy 数组
            buffered = BytesIO()
            # np.save(buffered, audio, allow_pickle=False)
            sf.write(buffered, audio, sample_rate, format='WAV')
            audio_data = buffered.getvalue()
        else:
            raise ValueError("Unsupported audio type")
        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
        return audio_base64

    def model_inference(self, list_data_dict, bs=1):
        prompt = list_data_dict[0]['conversations'][0]['value']
        n = 1
        if n == 1:
            last_n_obs = list_data_dict[0].get('image', [])[-1:]
        else:
            last_n_obs = list_data_dict[0].get('video', [])[-(n-1):] + list_data_dict[0].get('image', [])[-1:]
        # TODO: 构建interleaved的messages
        text_list = prompt.split('<image>')
        image_list = list_data_dict[0].get('image', [])[:-1] + last_n_obs
        content_list = []
        assert len(text_list) >= len(list_data_dict[0].get('image', [])[:-1])+1
        for i in range(max(len(text_list), len(image_list))):
            if i < len(text_list):
                content_list.append({"type": "text", "text": text_list[i]})
            if i < len(image_list):
                content_list.append({"type": "image_url", "image_url": {"url": f'data:image/png;base64,{self.encode_image(image_list[i], 336)}'}})
        new_content_list = []
        for content in content_list:
            if content['type'] == 'text' and '<audio>' in content['text']:
                audio = list_data_dict[0].get('audio')
                text_1, text_2 = content['text'].split('<audio>')
                new_content_list.append({"type": "text", "text": text_1})
                if 'qwen' in self.args.vlm_type:
                    new_content_list.append({"type": "audio_url", "audio_url": {"url": f'data:audio/wav;base64,{self.encode_audio(audio)}'}})
                else:
                    new_content_list.append({"type": "input_audio", "input_audio": self.encode_audio(audio)})
                new_content_list.append({"type": "text", "text": text_2})
            else:
                new_content_list.append(content)
        
        if 'qwen' in self.args.vlm_type:
            output_text = self.vlm.generate(new_content_list)
        else:
            output_text = self.vlm.generate(prompt, self.model_type, images=last_n_obs, content_list=content_list)
        # output_text = '[1,1,1,1,1,1,1,1]' if self.time_step < 16 else '[0,0,0,0,0,0,0]' # DEBUG
        return output_text
    

    def decode_actions(self, vlm_output):
        # try:
        #     if "move forward" in vlm_output.lower():
        #         action = 1
        #     elif "turn left" in vlm_output.lower():
        #         action = 2
        #     elif "turn right" in vlm_output.lower():
        #         action = 3
        #     elif "stop" in vlm_output.lower():
        #         action = 0
        #     else:
        #         action = 4
        #     return np.array([[action]])
        # except:
        #     return []
        try:
            match = re.search(r'\[([0-9, ]+)\]', vlm_output)
            if match:
                # 提取到的匹配部分字符串
                action_str = match.group(0)
                # 去掉两端的中括号并拆分成数字
                actions = action_str.strip('[]').split(',')
                # 转换成整数并返回列表
                return np.array([[int(action.strip()) for action in actions]])
            else:
                # 如果没有找到符合的列表，返回空列表
                return []
        except:
            return []


    def act(self, obs, info, current_episode):
        # if self.time_step >= 100:
        #     return {"action": 0}
        self.current_episode = current_episode
        self.scene_id = current_episode.scene_id.split('/')[-1].split('.')[0]
        self.episode_id = current_episode.episode_id

        if self.oracle_stop and self.is_goal_reached(info['distance_to_goal']):
            action = 0
            self.actions.append([action])
            self.thoughts.append("Oracle Stop!")
        else:
            if len(self.actions_buffer) == 0:
                list_data_dict = [self.prepare_template_data(obs)]
                vlm_output = self.model_inference(list_data_dict)
                actions = self.decode_actions(vlm_output) # (bs, action_num)
                if len(actions) == 0:
                    actions = self.random_explore()
                for action in actions[0]:
                    if len(self.actions_buffer) == 6: ## tmp chunk(4/8), delete
                        break
                    action = action.item()
                    if action == 4: # FIXME: tmp. subtask_stop, not implemented
                        continue
                    if self.oracle_stop and action == 0:
                        continue
                    self.actions_buffer.append(action)
                print(f"[Episode] {self.episode_id} | [Step] {self.time_step} | [Dist] {info['distance_to_goal']:.2f} | [Action] {[a.item() for a in actions[0]]} | [CoT] {vlm_output}")
                self.thoughts.append(vlm_output)
                self.actions.append(actions[0].tolist())
                # print(cot)
                # action = actions[0] # debug
            if len(self.actions_buffer) == 0:
                action = self.random_explore()[0][0].item()
                self.random_steps += 1
            else:
                action = self.actions_buffer.popleft()
        
        self.poses.append(self.pose)
        self.rgb_list.append(Image.fromarray(obs['rgb']).convert("RGB"))
        self.time_step += 1
        self.visualize(obs, info, action)

        return {"action": action}


    def stats(self):
        metrics = self._calculate_metric(self.env.get_metrics())
        return {
            "metrics": metrics,
            "steps": self.time_step,
            "random_steps": self.random_steps,
            "llm_failed_num": self.llm_failed_num,
            "thoughts": self.thoughts,
            "actions": self.actions,
            "poses": self.poses,
        }


class NaVid_Agent(Agent):
    def __init__(self, env, model_path, result_path, require_map=True):
        
        print("Initialize NaVid")
        
        self.env = env
        self.result_path = result_path
        self.require_map = require_map
        self.conv_mode = "vicuna_v1"
        os.makedirs(self.result_path, exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "log"), exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "video"), exist_ok=True)


        sys.path.append('model/baselines/NaVid-VLN-CE')
        from navid.model.builder import load_pretrained_model as load_navid_model
        self.model_name = get_model_name_from_path(model_path)
        self.tokenizer, self.model, self.image_processor, self.context_len = load_navid_model(model_path, None, get_model_name_from_path(model_path))


        print("Initialization Complete")

        
        self.promt_template = "Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations and an image of the current observation <image>. Your assigned task is: '{}'. Analyze this series of images to decide your next move, which could involve turning left or right by a specific degree or moving forward a certain distance."

        self.history_rgb_tensor = None
        
        self.rgb_list = []
        self.topdown_map_list = []

        self.count_id = 0
        self.reset()


    def process_images(self, rgb_list):
        
        start_img_index = 0
        
        if self.history_rgb_tensor is not None:
            start_img_index = self.history_rgb_tensor.shape[0]
        
        batch_image = np.asarray(rgb_list[start_img_index:])
        video = self.image_processor.preprocess(batch_image, return_tensors='pt')['pixel_values'].half().cuda()

        if self.history_rgb_tensor is None:
            self.history_rgb_tensor = video
        else:
            self.history_rgb_tensor = torch.cat((self.history_rgb_tensor, video), dim = 0)
        

        return [self.history_rgb_tensor]


    def predict_inference(self, prompt):
        question = prompt.replace(DEFAULT_IMAGE_TOKEN, '').replace('\n', '')
        qs = prompt

        VIDEO_START_SPECIAL_TOKEN = "<video_special>"
        VIDEO_END_SPECIAL_TOKEN = "</video_special>"
        IMAGE_START_TOKEN = "<image_special>"
        IMAGE_END_TOKEN = "</image_special>"
        NAVIGATION_SPECIAL_TOKEN = "[Navigation]"
        IAMGE_SEPARATOR = "<image_sep>"
        image_start_special_token = self.tokenizer(IMAGE_START_TOKEN, return_tensors="pt").input_ids[0][1:].cuda()
        image_end_special_token = self.tokenizer(IMAGE_END_TOKEN, return_tensors="pt").input_ids[0][1:].cuda()
        video_start_special_token = self.tokenizer(VIDEO_START_SPECIAL_TOKEN, return_tensors="pt").input_ids[0][1:].cuda()
        video_end_special_token = self.tokenizer(VIDEO_END_SPECIAL_TOKEN, return_tensors="pt").input_ids[0][1:].cuda()
        navigation_special_token = self.tokenizer(NAVIGATION_SPECIAL_TOKEN, return_tensors="pt").input_ids[0][1:].cuda()
        image_seperator = self.tokenizer(IAMGE_SEPARATOR, return_tensors="pt").input_ids[0][1:].cuda()

        if self.model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs.replace('<image>', '')
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs.replace('<image>', '')

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        token_prompt = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').cuda()
        indices_to_replace = torch.where(token_prompt == -200)[0]
        new_list = []
        while indices_to_replace.numel() > 0:
            idx = indices_to_replace[0]
            new_list.append(token_prompt[:idx])
            new_list.append(video_start_special_token)
            new_list.append(image_seperator)
            new_list.append(token_prompt[idx:idx + 1])
            new_list.append(video_end_special_token)
            new_list.append(image_start_special_token)
            new_list.append(image_end_special_token)
            new_list.append(navigation_special_token)
            token_prompt = token_prompt[idx + 1:]
            indices_to_replace = torch.where(token_prompt == -200)[0]
        if token_prompt.numel() > 0:
            new_list.append(token_prompt)
        input_ids = torch.cat(new_list, dim=0).unsqueeze(0)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)

        imgs = self.process_images(self.rgb_list)


        cur_prompt = question
        with torch.inference_mode():
            self.model.update_prompt([[cur_prompt]])
            output_ids = self.model.generate(
                input_ids,
                images=imgs,
                do_sample=True,
                temperature=0.2,
                max_new_tokens=1024,
                use_cache=True,
                stopping_criteria=[stopping_criteria])

        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()

        return outputs


    def extract_result(self, output):
        # id: 0-stop, 1 move forward, 2 turn left, 3 turn right

        if "stop" in output:
            return 0, None
        elif "forward" in output:
            match = re.search(r'-?\d+', output)
            if match is None:
                return None, None
            match = match.group()
            return 1, float(match)
        elif "left" in output:
            match = re.search(r'-?\d+', output)
            if match is None:
                return None, None
            match = match.group()
            return 2, float(match)
        elif "right" in output:
            match = re.search(r'-?\d+', output)
            if match is None:
                return None, None
            match = match.group()
            return 3, float(match)

        return None, None


    def addtext(self, image, instuction, navigation):
        h, w = image.shape[:2]
        new_height = h + 150
        new_image = np.zeros((new_height, w, 3), np.uint8)
        new_image.fill(255)  
        new_image[:h, :w] = image

        font = cv2.FONT_HERSHEY_SIMPLEX
        textsize = cv2.getTextSize(instuction, font, 0.5, 2)[0]
        textY = h + (50 + textsize[1]) // 2

        y_line = textY + 0 * textsize[1]



        words = instuction.split(' ')
        max_width = new_image.shape[1]
        x = 10
        line = ""

        for word in words:

            test_line = line + ' ' + word if line else word
            test_line_size, _ = cv2.getTextSize(test_line, font, 0.5, 2)

            if test_line_size[0] > image.shape[1] - x:
                cv2.putText(new_image, line, (x, y_line ), font, 0.5, (0, 0, 0), 2)
                line = word
                y_line += textsize[1]+5
            else:
                line = test_line


        if line:

            cv2.putText(new_image, line, (x, y_line), font, 0.5, (0, 0, 0), 2)


        y_line = y_line + 1 * textsize[1] + 10
        new_image = cv2.putText(new_image, navigation, (x, y_line), font, 0.5, (0, 0, 0), 2)

        return new_image


    def reset(self):
                
        if self.require_map:
            if len(self.topdown_map_list)!=0:
                output_video_path = os.path.join(self.result_path, "video","{}.gif".format(self.episode_id))

                imageio.mimsave(output_video_path, self.topdown_map_list)

        self.history_rgb_tensor = None
        self.transformation_list = []
        self.rgb_list = []
        self.topdown_map_list = []
        self.last_action = None
        self.count_id += 1
        self.count_stop = 0
        self.pending_action_list = []

        self.first_forward = False
        self.time_step = 0
        

    def act(self, obs, info, current_episode):
        self.current_episode = current_episode
        self.episode_id = current_episode.episode_id
        instruction = current_episode.vln_instruction["text"]
        rgb = obs["rgb"]
        self.rgb_list.append(rgb)

        if self.require_map:
            top_down_map = maps.colorize_draw_agent_and_fit_to_height(info["top_down_map_vlnce"], rgb.shape[0])
            output_im = np.concatenate((rgb, top_down_map), axis=1)

        if len(self.pending_action_list) != 0 :
            temp_action = self.pending_action_list.pop(0)
            
            if self.require_map:
                img = self.addtext(output_im, instruction, "Pending action: {}".format(temp_action))
                self.topdown_map_list.append(img)
            
            
            return {"action": temp_action}


        navigation_qs = self.promt_template.format(instruction)
        navigation = self.predict_inference(navigation_qs)
        print(f"[Episode] {self.episode_id} | [Step] {self.time_step} | [Pred] {navigation} | [Dist] {info['distance_to_goal']:.2f}")
        
        if self.require_map:
            img = self.addtext(output_im, instruction, navigation)
            self.topdown_map_list.append(img)


        action_index, num = self.extract_result(navigation[:-1])

        if action_index == 0:
            self.pending_action_list.append(0)
        elif action_index == 1:
            for _ in range(min(3, int(num/25))):
                self.pending_action_list.append(1)

        elif action_index == 2:
            for _ in range(min(3,int(num/30))):
                self.pending_action_list.append(2)

        elif action_index == 3:
            for _ in range(min(3,int(num/30))):
                self.pending_action_list.append(3)
        
        if action_index is None or len(self.pending_action_list)==0:
            self.pending_action_list.append(random.randint(1, 3))
            # Primarily unused, intended to complete the pipeline logic.

        self.time_step += 1
        return {"action": self.pending_action_list.pop(0)}

    def stats(self):
        info = self.env.get_metrics()
        metrics = self._calculate_metric(info)
        target_key = {"distance_to_goal", "success", "spl", "soft_spl", "path_length", "oracle_success"}
        info = {k: info[k] for k in target_key if k in info}
        info.update({"steps": self.time_step})
        info.update({"metrics": metrics})
        return info
