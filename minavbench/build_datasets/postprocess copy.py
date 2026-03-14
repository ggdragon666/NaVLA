import os
import json
import argparse
import tarfile
import numpy as np
from tqdm import tqdm

def statistic_episode():
    """
        Total scenes: 131
        Total episodes(audio|valid|*): 14279 | 41658 | 65500
        Average episodes per scene: 318.0
    """
    episode_root = 'data/datasets/instruction'
    scenes = os.listdir(episode_root)
    total_episodes = 0
    total_episodes_with_audio = 0
    for scene in scenes:
        scene_dir = os.path.join(episode_root, scene)
        episodes = os.listdir(scene_dir)
        valid_episodes = []
        episodes_with_audio = []
        for episode in episodes:
            episode_dir = os.path.join(scene_dir, episode)
            if len(os.listdir(episode_dir)) != 0:
                valid_episodes.append(episode)
            else:
                continue
            if "audio" in os.listdir(episode_dir):
                episodes_with_audio.append(episode)
        print(f"Scene {scene}: {len(episodes_with_audio)} | {len(valid_episodes)} | {len(episodes)}")

        total_episodes += len(valid_episodes)
        total_episodes_with_audio += len(episodes_with_audio)

    print(f"Total scenes: {len(scenes)}")
    print(f"Total episodes: {total_episodes_with_audio} | {total_episodes} | {len(scenes)*500}")
    print(f"Average episodes per scene: {total_episodes/len(scenes)}")

def integrate_audio_path(args):
    episode_root = 'data/datasets/instruction'
    scenes = os.listdir(episode_root)
    scenes = scenes[args.chunk_id::args.num_chunks]
    print(f"Processing {len(scenes)} scenes: {scenes}")
    processed = 0
    for scene in tqdm(scenes):
        scene_dir = os.path.join(episode_root, scene)
        episodes = os.listdir(scene_dir)
        for episode in episodes:
            episode_dir = os.path.join(scene_dir, episode)
            # 处理有audio goal的episode
            if "audio" not in os.listdir(episode_dir):
                continue
            if "episode_bak.json" in os.listdir(episode_dir):
                processed += 1
                continue
            # 找到audio goal是第几个
            with open(os.path.join(episode_dir, "episode.json"), 'r') as f:
                episode_json = json.load(f)
            with open(os.path.join(episode_dir, "info.json"), 'r') as f:
                info_json = json.load(f)
            audio_goal_index = info_json["modality_info"].index(0)
            assert episode_json["goals"][audio_goal_index]["modality"] == "audio"
            # audio文件路径加入episode.json
            audio_file = info_json["audio_source"].replace("/mnt/cephfs/home/lichanghao/project/NaVLA/minavbench/", "")
            episode_json["goals"][audio_goal_index]["modality_info"] = audio_file
            # 备份原episode.json, 保存新episode.json
            os.rename(os.path.join(episode_dir, "episode.json"), os.path.join(episode_dir, "episode_bak.json"))
            with open(os.path.join(episode_dir, "episode.json"), 'w') as f:
                json.dump(episode_json, f)
            processed += 1
    print(f"Processed {processed} episodes.")

def change_audio_npy_name():
    episode_root = 'data/datasets/instruction'
    scenes = os.listdir(episode_root)
    for scene in tqdm(scenes):
        scene_dir = os.path.join(episode_root, scene)
        episodes = os.listdir(scene_dir)
        for episode in episodes:
            episode_dir = os.path.join(scene_dir, episode)
            if "audio" not in os.listdir(episode_dir):
                continue
            audio_dir = os.path.join(episode_dir, "audio")
            for audio_file in os.listdir(audio_dir):
                if audio_file.endswith(".npy"):
                    step = int(audio_file.split(".")[0]) * 8
                    audio_renamed = f"{step}.npy"
                    os.rename(os.path.join(audio_dir, audio_file), os.path.join(audio_dir, audio_renamed))

def pack_episode():
    files_to_pack = []
    episode_root = 'data/datasets/instruction'
    scenes = os.listdir(episode_root)
    for scene in tqdm(scenes, desc="Finding Files to Pack"):
        scene_dir = os.path.join(episode_root, scene)
        # 遍历每个episode
        episodes = os.listdir(scene_dir)
        for episode in episodes:
            episode_dir = os.path.join(scene_dir, episode)
            
            # 检查是否为目录
            if not os.path.isdir(episode_dir):
                continue

            # 如果有 episode.json 文件，添加它
            episode_json_path = os.path.join(episode_dir, 'episode.json')
            if os.path.isfile(episode_json_path):
                files_to_pack.append(episode_json_path)
            
            # 如果有 audio 子目录，添加它
            audio_dir_path = os.path.join(episode_dir, 'audio')
            if os.path.isdir(audio_dir_path):
                files_to_pack.append(audio_dir_path)

    # 在遍历完后打包整个目录
    print(f"Packing {len(files_to_pack)} files...")
    tar_filename = 'episodes.tar.gz'
    with tarfile.open(tar_filename, 'w:gz') as tar:
        for i, file in enumerate(tqdm(files_to_pack, desc="Packing Files", total=len(files_to_pack))):
            # 使用相对路径将文件添加到tar.gz中
            tar.add(file, arcname=os.path.relpath(file, episode_root))

    print(f"Successfully packed {tar_filename}")

import glob
import random
import copy
from lm_utils import GPTPrompt, GPT

class SoundNounPhrasePrompt(GPTPrompt):
    system_prompt = """
        Transform the given keywords into descriptive noun phrases that include sound information. 
        Ensure the phrases can naturally fit into the sentence: "Navigate to the {}."
    """

    example_questions = [
        """{\'object\': \'bed\', \'keyword\': \'bed squeak\'}""",
        """{\'object\': \'tv\', \'keyword\': \'static tv sound\'}""",
        """{\'object\': \'table\', \'keyword\': \'table surface tapping\'}""",
    ]

    example_answers = [
        "squeaky bed",
        "TV that makes static noise",
        "table with a tapping sound."
    ]

def convert_audio_to_noun_phrase():
    audio_json = json.load(open('data/Audio/S2Audio/category_to_audios_mapping.json', 'r'))
    new_data = []

    # get all valid audio
    prefix_path = 'data/Audio/'
    audio_dir = 'data/Audio/S2Audio/audio'
    audio_list = []
    for category, keyword_audios in audio_json.items():
        for keyword, audios in keyword_audios.items():
            for audio_item in audios:
                matched_files = glob.glob(f"{audio_dir}/{category}/{audio_item['id']}*")
                if matched_files:
                    audio_item['audio'] = matched_files[0].replace(prefix_path, '')
                    audio_item['category'] = category
                    audio_item['keyword'] = keyword
                    audio_list.append(audio_item)
    
    # construct prompts
    items_dict = dict()
    for item in audio_list:
        if item['keyword'] not in items_dict:
            items_dict[item['keyword']] = {"object": item['category'], "keyword": item['keyword']}
    for k, v in items_dict.items():
        items_dict[k]['prompt'] = str(v)

    # prompt gpt
    answers = []
    model = 'gpt-4o'
    gpt = GPT(model_name=model, max_tokens=200, temperature=0.5, attempts=5, api_key='sk-SJ74i4hEpIwbiIImAmk9kBTi9nM7RFwHYKS2DBeIv1nyYbov', prompt_util=SoundNounPhrasePrompt())
    for item in items_dict.values():
        prompt = item['prompt']
        response = gpt.generate(prompt, model=model, with_fewshot=True)
        print(response)
        answers.append(response)
        item['answer'] = response
    
    # construct new data
    for i, item in tqdm(enumerate(audio_list)):
        new_item = copy.deepcopy(item)
        new_item['noun_phrase'] = items_dict[item['keyword']].get('answer', '')
        new_data.append(new_item)

    with open(f'data/Audio/S2Audio/noun.json', 'w') as f:
        json.dump(new_data, f)

def create_episode_for_llm_json():
    audio_mapping = json.load(open('data/Audio/S2Audio/noun_dict.json', 'r'))
    category_mapping = json.load(open('data/datasets/minavbench/metadata/category_mapping.json', 'r'))
    audio_mapping = {k: v["noun_phrase"] for k, v in audio_mapping.items()}
    category_mapping = {k: v["goat_category"] for k, v in category_mapping.items()}
    def process_modality_info(goal_info):
        if goal_info['modality'] == 'audio':
            audio_file = goal_info['modality_info'].replace("data/datasets/minavbench/", "")
            audio_noun_phrase = audio_mapping[audio_file]
            return audio_noun_phrase
        elif goal_info['modality'] == 'image':
            raw_category = goal_info['object_id'].split('_')[0]
            category = category_mapping.get(raw_category, raw_category)
            return f"the {category} specified in the image"
        else:
            return goal_info['modality_info']
        
    def get_direction(DoG):
        if 0<DoG<np.pi/2:
            direction_text = 'left front'
        elif -np.pi/2<DoG<0:
            direction_text = 'right front'
        elif np.pi/2<DoG<np.pi:
            direction_text = 'left rear'
        elif -np.pi<DoG<-np.pi/2:
            direction_text = 'right rear'
        elif DoG==0:
            direction_text = 'forward'
        elif DoG==np.pi/2:
            direction_text = 'left'
        elif DoG>=np.pi or DoG<=-np.pi:
            direction_text = 'backward'
        elif DoG==-np.pi/2:
            direction_text = 'right'
        return direction_text

    def make_data_complete(simple_data, scene_id, episode_id):
        prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on the current observation and historical observations, infer the direction of the landmark or target object relative to your position, and plan your next action.\n <p>Instruction: {instruction}</p>\n <p>Current RGB Observation: <image></p>."
        complete_data = {
            'id': simple_data['id'],
            'conversations': simple_data['conversations'],
            'action': simple_data['action'],
            'image': os.path.join(scene_id, episode_id, 'rgb', simple_data['image']),
        }
        if 'audio' in simple_data:
            complete_data['audio'] = simple_data['audio']
            complete_data['reverb'] = os.path.join(scene_id, episode_id, 'audio', simple_data['reverb'])
            prompt_template += "\n <p>Current Audio Observation: <audio></p>."
        if 'video' in simple_data:
            complete_data['video'] = [os.path.join(scene_id, episode_id, 'rgb', frame_file) for frame_file in simple_data['video']]
            prompt_template += "\n <p>History Observation: <video></p>."
        prompt = prompt_template.format(instruction=simple_data['conversations'][0]['value'])
        complete_data['conversations'][0]['value'] = prompt
        return complete_data
    
    def check_valid(data, dataset_dir='data/datasets/minavbench/episodes', audio_dir='data/datasets/minavbench/audio'):
        if 'audio' in data and not os.path.exists(os.path.join(audio_dir, data['audio'])):
            print(f"Invalid audio path: {data['audio']}")
            return False
        if 'reverb' in data and not os.path.exists(os.path.join(dataset_dir, data['reverb'])):
            print(f"Invalid reverb path: {data['reverb']}")
            return False
        if not os.path.exists(os.path.join(dataset_dir, data['image'])):
            print(f"Invalid image path: {data['image']}")
            return False
        if 'video' in data:
            for frame_file in data['video']:
                if not os.path.exists(os.path.join(dataset_dir, frame_file)):
                    print(f"Invalid video path: {frame_file}")
                    return False
        return True
    
    all_data = []
    CoT_template = "Currently, I need to find the {i_th} {goal_type}: {modality_info}. Based on my current observation, the {goal_type} is to my {direction}. "
    i_th_text = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']
    dataset_dir = 'data/datasets/minavbench/episodes'
    for scene_id in tqdm(os.listdir(dataset_dir)):
        for episode_id in os.listdir(os.path.join(dataset_dir, scene_id)):
            episode_file = os.path.join(dataset_dir, scene_id, episode_id, 'episode.json')
            episode_info = json.load(open(episode_file, 'r'))
            steps = len(episode_info['steps'])

            for chunk_id in range(0, steps, 8): # 每次预测未来8步
                chunk_range = (chunk_id, min(chunk_id+8, steps)) # 这是action的range，obs(image和audio)要+1，因为有初始观测
                curr_step_info = episode_info['steps'][chunk_range[1]-1]
                goals_num = len(episode_info['goals']) # 3
                curr_stage = min(curr_step_info['stage'], goals_num-1) # 0, 1, 2
                i_th = i_th_text[curr_stage] if curr_stage+1 < goals_num else 'final'
                goal_type = 'landmark' if curr_stage+1 < goals_num else 'goal object'
                answer = CoT_template.format(
                    i_th=i_th, 
                    goal_type=goal_type, 
                    modality_info=process_modality_info(episode_info['goals'][curr_stage]),
                    direction=get_direction(curr_step_info['DoG'])
                ) + "Therefore, I should [NAV]"
                answer = answer.replace("...", "!@#").replace("..", ".").replace("!@#", "...")
                ## simple方便轻量存储
                simple_data = {
                    "id": f"{scene_id}_{episode_id}_{chunk_id+1}",
                    "conversations": [
                        {'from': 'human', 'value': episode_info['instruction_final']},
                        {'from': 'gpt', 'value': answer},
                    ],
                    "video": [f'{i}.png' for i in range(*chunk_range)],
                    "image": f'{chunk_range[1]}.png',
                    "action": [episode_info['steps'][i]['action'] for i in range(*chunk_range)],
                }
                audio_goal = [item for item in episode_info['goals'] if item.get("modality") == "audio"]
                if len(audio_goal) > 0:
                    audio = audio_goal[0]["modality_info"].replace("data/datasets/minavbench/audio/", "")
                    reverb = f'{chunk_range[1]}.npy'
                    simple_data["audio"] = audio
                    simple_data["reverb"] = reverb
                # 最后一个chunk
                if chunk_range[1] >= steps:
                    simple_data["id"] = f"{scene_id}_{episode_id}_-1"
                    diff = 8 - (chunk_range[1] - chunk_range[0])
                    simple_data["action"] += [0] * diff # 补全8步
                    if diff > 0: # 最后不满8步
                        del simple_data["audio"]
                ## 转成完整数据
                complete_data = make_data_complete(simple_data, scene_id, episode_id)
                ## 检查有效性
                if check_valid(complete_data):
                    all_data.append(complete_data)
    print(f"Total data: {len(all_data)}")
    with open('data/datasets/minavbench/all_episodes_for_llm.json', 'w') as f:
        json.dump(all_data, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--chunk_id", type=int, default=0, help="0, 1, ..., num_chunks-1")
    parser.add_argument("-n", "--num_chunks", type=int, default=1)
    parser.add_argument("-d", "--dir", type=str, default="data/datasets/instruction_0.18")
    args = parser.parse_args()

    # statistic_episode()
    # integrate_audio_path(args)
    # pack_episode()
    # change_audio_npy_name()

    # convert_audio_to_noun_phrase()
    create_episode_for_llm_json()