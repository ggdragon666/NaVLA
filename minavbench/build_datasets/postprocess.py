import os
import copy
import glob
import gzip
import json
import argparse
import tarfile
import numpy as np
from torch import rand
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

def statistic_episode_from_json(split='train'):
    import gzip
    import random
    from collections import defaultdict
    if split == 'train':
        dataset_dir = 'data/datasets/minavbench/episodes'
        split_dir = 'episodes'
    else:
        dataset_dir = 'data/datasets/minavbench/val'
        split_dir = 'val'
    all_scenes = sorted(os.listdir(dataset_dir))
    all_steps = []
    all_gt_actions = []
    for scene_id in tqdm(all_scenes):
        episode_num = 0
        for episode_id in tqdm(os.listdir(os.path.join(dataset_dir, scene_id))):
            episode_file = os.path.join(dataset_dir, scene_id, episode_id, 'episode.json')
            if not os.path.exists(episode_file):
                continue
            if episode_num > 10 and split == 'val':
                break
            episode_num += 1
            episode_info = json.load(open(episode_file, 'r'))
            steps = len(episode_info['steps'])
            gt_actions = [episode_info['steps'][i]['action'] for i in range(steps)]
            gt_actions = [4 if (action==0 and i!=steps-1) else action for i, action in enumerate(gt_actions)] ## NEW: 4，表示找到landmark
            all_steps.append(steps)
            all_gt_actions.append(gt_actions)
    print(len(all_steps))
    steps_distribution = {i: 0 for i in range(max(all_steps)+1)}
    for steps in all_steps: steps_distribution[steps] += 1
    actions_distribution = {i: 0 for i in [0, 1, 2, 3, 4]} # {0: 43908, 1: 1507305, 2: 637448, 3: 599357, 4: 94305}
    for actions in all_gt_actions:
        for action in actions:
            actions_distribution[action] += 1
    stats = {
        'num_episodes': len(all_steps),
        'max_steps': max(all_steps),
        'min_steps': min(all_steps),
        'steps_distribution': steps_distribution,
        'actions_distribution': actions_distribution
    }
    with open(f'data/datasets/minavbench/stats_{split}.json', 'w') as f:
        json.dump(stats, f)

    # TODO: 统计物体
    # episode_root = 'data/datasets/minavbench/episodes'
    # scene_anno_root = 'data/datasets/minavbench/scene_annotations'
    # scenes = os.listdir(episode_root)
    # category2episode = defaultdict(set)
    # total_episodes = 0
    # total_episodes_with_audio = 0
    # for scene in tqdm(scenes):
    #     scene_annotation = json.load(gzip.open(f'data/datasets/minavbench/scene_annotations/{scene}_lang.json.gz', 'rt', encoding='utf-8'))
    #     episode_files = glob.glob(f"{episode_root}/{scene}/**/episode.json")
    #     total_episodes += len(episode_files)
    #     for episode_file in episode_files:
    #         episode = json.load(open(episode_file, 'r'))
    #         for obj in episode['goals']:
    #             obj_info = scene_annotation[obj['object_id']]
    #             obj_category = obj_info['object_category']
    #             category2episode[obj_category].add(episode_file)
    # category_num = [(k, len(v)) for k, v in category2episode.items()]
    # category_num = sorted(category_num, key=lambda x: x[1])
    # unseen_category_num = 30 # unseen category类别。挑30个最少的
    # remove_categories = random.sample(category_num[:200], unseen_category_num) # 随机挑30个？
    # remove_episode = set()  # 不要的episodes
    # for remove_category, num in remove_categories:
    #     remove_episode.update(category2episode[remove_category])
    # print(f"Total episodes: {total_episodes}")
    # print(f"Remove episodes: {len(remove_episode)}")
    # with open('data/datasets/minavbench/remove_episode.json', 'w') as f:
    #     json.dump(list(remove_episode), f)

    # d = {'category_episode_mapping':{k: [f"{item.split('/')[-3]}/{item.split('/')[-2]}" for item in v] for k, v in category2episode.items()}}
    # with open('data/datasets/minavbench/stats.json', 'w') as f:
    #     json.dump(d, f)

    # # 统计goat-bench
    # category2episode = defaultdict(set)
    # for scene in tqdm(os.listdir('data/datasets/goat_bench/v1/train/content')):
    #     scene = scene.split('.')[0]
    #     episodes = json.load(gzip.open(f'data/datasets/goat_bench/v1/train/content/{scene}.json.gz', 'rt', encoding='utf-8'))['episodes']
    #     for episode in episodes:
    #         categories = [goal[0] for goal in episode['tasks']]
    #         for obj_category in categories:
    #             category2episode[obj_category].add(f"{scene}_{episode['episode_id']}")

    # d = {'category_episode_mapping': {k: list(v) for k, v in category2episode.items()}}
    # with open('data/datasets/goat_bench/stats.json', 'w') as f:
    #     json.dump(d, f)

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

def create_episode_for_llm_json(split='val', interval=8, action_chunk_size=8):
    """1. [episode.json] → all_complete_data.json"""
    audio_mapping = json.load(open('data/datasets/minavbench/metadata/noun_dict.json', 'r'))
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

    def make_data_complete(simple_data, scene_id, episode_id, split_dir='episodes'):
        prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on the current observation and historical observations, infer the direction of the landmark or target object relative to your position, and plan your next action.\n <p>Instruction: {instruction}</p>\n <p>Current RGB Observation: <image></p>."
        complete_data = {
            'id': simple_data['id'],
            'conversations': simple_data['conversations'],
            'action': simple_data['action'],
        }
        if 'image' in simple_data:
            images = simple_data['image']
            images[-1] = os.path.join(split_dir, scene_id, episode_id, 'rgb', images[-1]) # 最后一个是obs
            for i in range(len(images)-1):  # 前面是image-goal
                images[i] = os.path.join('goal_images', scene_id, images[i])
            complete_data['image'] = images
        if 'audio' in simple_data:
            complete_data['audio'] = simple_data['audio']
            complete_data['reverb'] = os.path.join(split_dir, scene_id, episode_id, 'audio_1', simple_data['reverb'])
            prompt_template += "\n <p>Current Audio Observation: <audio></p>."
        if 'video' in simple_data:
            final_frame_idx = int(simple_data['video'][0].split('.')[0])
            complete_data['video'] = [os.path.join(split_dir, scene_id, episode_id, 'rgb', f'{i}.png') for i in range(final_frame_idx+1)]
            prompt_template += "\n <p>History Observation: <video></p>."
        prompt = prompt_template.format(instruction=simple_data['conversations'][0]['value'])
        complete_data['conversations'][0]['value'] = prompt
        return complete_data
    
    def check_valid(data, dataset_dir='data/datasets/minavbench', audio_dir='data/datasets/minavbench/audio'):
        if 'audio' in data and not os.path.exists(os.path.join(audio_dir, data['audio'])):
            print(f"Invalid audio path: {data['audio']}")
            return False
        if 'reverb' in data and not os.path.exists(os.path.join(dataset_dir, data['reverb'])):
            print(f"Invalid reverb path: {data['reverb']}")
            return False
        if 'image' in data:
            for image_file in data['image']:
                if not os.path.exists(os.path.join(dataset_dir, image_file)):
                    print(f"Invalid image path: {image_file}")
                    return False
        if 'video' in data:
            for frame_file in data['video']:
                if not os.path.exists(os.path.join(dataset_dir, frame_file)):
                    print(f"Invalid video path: {frame_file}")
                    return False
        return True
    
    all_simple_data = []
    all_complete_data = []
    CoT_template = "Currently, I need to find the {i_th} {goal_type}: {modality_info}. Based on my current observation, the {goal_type} is to my {direction}. "
    i_th_text = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']
    if split == 'train':
        dataset_dir = 'data/datasets/minavbench/episodes'
        split_dir = 'episodes'
    else:
        dataset_dir = 'data/datasets/minavbench/val'
        split_dir = 'val'
    for scene_id in tqdm(os.listdir(dataset_dir)):
        episode_num = 0
        for episode_id in tqdm(os.listdir(os.path.join(dataset_dir, scene_id))):
            episode_file = os.path.join(dataset_dir, scene_id, episode_id, 'episode.json')
            if not os.path.exists(episode_file):
                continue
            if episode_num > 10 and split == 'val':
                break
            episode_num += 1
            episode_info = json.load(open(episode_file, 'r'))
            steps = len(episode_info['steps'])
            gt_actions = [episode_info['steps'][i]['action'] for i in range(steps)]
            gt_actions = [4 if (action==0 and i!=steps-1) else action for i, action in enumerate(gt_actions)] # 0表示停止，但是不是最后一步，转为6，表示找到landmark
            for chunk_id in range(0, steps, interval): # 每次预测未来8步
                curr_range = (max(0, chunk_id-action_chunk_size), chunk_id) # 当前obs
                next_range = (chunk_id, min(chunk_id+action_chunk_size, steps)) # 预测下一步action
                goals_num = len(episode_info['goals']) # 3
                if chunk_id == 0:
                    curr_stage = 0
                    direction = episode_info['instruction'].split('{', 1)[1].split('}')[0]
                else:
                    curr_step_info = episode_info['steps'][chunk_id-1] # steps[7]中的信息表示执行了steps[7]['action']后的状态
                    curr_stage = min(curr_step_info['stage'], goals_num-1) # 0, 1, 2
                    direction = get_direction(curr_step_info['DoG'])
                i_th = i_th_text[curr_stage] if curr_stage+1 < goals_num else 'final'
                goal_type = 'landmark' if curr_stage+1 < goals_num else 'goal object'
                answer = CoT_template.format(
                    i_th=i_th, 
                    goal_type=goal_type, 
                    modality_info=process_modality_info(episode_info['goals'][curr_stage]),
                    direction=direction
                ) + "Therefore, I should [NAV]"
                answer = answer.replace("...", "!@#").replace("..", ".").replace("!@#", "...")
                ## simple方便轻量存储
                images = []
                for goal in episode_info['goals']:
                    if goal['modality'] == 'image':
                        obj_id = goal['object_id']
                        goal_state = goal['modality_info'][0]
                        search_txt = f"fc{goal_state['frame_coverage']:.3f}_s{goal_state['clip_score']:.3f}_cs{goal_state['cropped_clip_score']:.3f}"
                        image = glob.glob(f'data/datasets/minavbench/goal_images/{scene_id}/{obj_id}/*{search_txt}.png')[0].replace(f'data/datasets/minavbench/goal_images/{scene_id}/', '')
                        images.append(image)
                images.append(f'{curr_range[1]}.png')
                simple_data = {
                    "id": f"{scene_id}_{episode_id}_{chunk_id}",
                    "conversations": [
                        {'from': 'human', 'value': episode_info['instruction_final']},
                        {'from': 'gpt', 'value': answer},
                    ],
                    "video": [f'{curr_range[1]-1}.png'],
                    "image": images,
                    "action": [gt_actions[i] for i in range(*next_range)],
                }
                audio_goal = [item for item in episode_info['goals'] if item.get("modality") == "audio"]
                if len(audio_goal) > 0:
                    audio = audio_goal[0]["modality_info"].replace("data/datasets/minavbench/audio/", "")
                    reverb = f'{curr_range[1]}.npy'
                    simple_data["audio"] = audio
                    simple_data["reverb"] = reverb
                # 第一个chunk
                if chunk_id == 0:
                    del simple_data["video"]
                # 最后一个chunk
                if chunk_id+interval >= steps:
                    simple_data["id"] = f"{scene_id}_{episode_id}_-1"
                if chunk_id+action_chunk_size >= steps:
                    diff = action_chunk_size - (steps - chunk_id)
                    simple_data["action"] += [0] * diff # 补全8步
                    if simple_data["action"][0] == 0:
                        simple_data['conversations'][1]['value'] = simple_data['conversations'][1]['value'].replace("Therefore, I should [NAV]", "I have reached the goal and should stop. Therefore, I should [NAV]")
                    else:
                        simple_data['conversations'][1]['value'] = simple_data['conversations'][1]['value'].replace("Therefore, I should [NAV]", "The goal is near, I need to approach it and stop. Therefore, I should [NAV]")
                ## 转成完整数据
                complete_data = make_data_complete(copy.deepcopy(simple_data), scene_id, episode_id, split_dir=split_dir)
                ## 检查有效性
                if check_valid(complete_data):
                    all_simple_data.append(simple_data)
                    all_complete_data.append(complete_data)
    print(f"Total data: {len(all_simple_data)}")
    # with open(f'data/datasets/minavbench/{split}_simple_data_iter{interval}.json', 'w') as f:
    #     json.dump(all_simple_data, f)
    with open(f'data/datasets/minavbench/{split}_complete_data_iter{interval}_chunk{action_chunk_size}.json', 'w') as f:
        json.dump(all_complete_data, f)

    frames_upbound = 50
    images_upbound = 3
    seq_lengths = [400 + 577*d['conversations'][0]['value'].count('<image>') + len(d.get('video', []))*3426/100 for d in all_complete_data] # 输给LLM的序列长度
    seq_lengths_upbound = [400 + 577*min(d['conversations'][0]['value'].count('<image>'),3) + min(len(d.get('video', [])),frames_upbound)*3426/100 for d in all_complete_data] # 输给LLM的序列长度
    print(f"Max seq length: {max(seq_lengths)} || {len([l for l in seq_lengths if l>4096])} samples exceed 4096 tokens.")
    print(f"Max seq length upbound: {max(seq_lengths_upbound)} || {len([l for l in seq_lengths_upbound if l>4096])} samples exceed 4096 tokens.")

def remove_unreasonable_episode(split='train', data_file='data/datasets/minavbench/all_complete_data.json'):
    """2.去除不合理episode: all_complete_data.json → all_complete_data_filterd.json"""
    # all_data = []
    # if split == 'train':
    #     dataset_dir = 'data/datasets/minavbench/episodes'
    # else:
    #     dataset_dir = 'data/datasets/minavbench/val_seen'
    # for scene_id in tqdm(os.listdir(dataset_dir)):
    #     for episode_id in tqdm(os.listdir(os.path.join(dataset_dir, scene_id))):
    #         episode_file = os.path.join(dataset_dir, scene_id, episode_id, 'episode.json')
    #         if not os.path.exists(episode_file):
    #             continue
    #         episode_info = json.load(open(episode_file, 'r'))
    #         del episode_info["steps"]
    #         all_data.append(episode_info)
    # removed_episode_1 = [d for d in all_data if d['geodesic_distance_2'] / d['geodesic_distance_1'] > 2] # 两次导航距离差距太大，曲线很弯(97)
    # removed_episode_2 = [d for d in all_data if len(set([g['object_id'] for g in d['goals']])) != len([g['object_id'] for g in d['goals']])] # 有重复goal(164)
    # removed_episode = removed_episode_1 + removed_episode_2
    # removed_episode_id = [f"{e['scene_id']}_{e['episode_id']}" for e in removed_episode]
    
    # save
    # with open('data/datasets/minavbench/removed_episode_id.json', 'w') as f:
    #     json.dump(removed_episode_id, f)

    # remove
    # for scene_id in tqdm(os.listdir(dataset_dir)):
    #     for episode_id in os.listdir(os.path.join(dataset_dir, scene_id)):
    #         if f"{scene_id}_{episode_id}" in removed_episode_id:
    #             # os.system(f"rm -rf {os.path.join(dataset_dir, scene_id, episode_id)}")
    #             # os.makedirs(os.path.join(dataset_dir, scene_id, episode_id))
    #             print(f"Remove {scene_id}_{episode_id}")
    
    removed_episode_id = json.load(open('data/datasets/minavbench/removed_episode_id.json', 'r'))

    # regenerate qa file
    all_complete_data = json.load(open(data_file, 'r'))
    all_complete_data_filtered = [d for d in all_complete_data if '_'.join(d['id'].split('_')[:2]) not in removed_episode_id]
    print(f'removed {len(all_complete_data)-len(all_complete_data_filtered)} episodes')
    with open(data_file.replace('.json','_filtered.json'), 'w') as f:
        json.dump(all_complete_data_filtered, f)
    # all_simple_data = json.load(open('data/datasets/minavbench/all_simple_data.json', 'r'))
    # all_simple_data_filtered = [d for d in all_simple_data if '_'.join(d['id'].split('_')[:2]) not in removed_episode_id]
    # with open('data/datasets/minavbench/all_simple_data_filtered.json', 'w') as f:
    #     json.dump(all_simple_data_filtered, f)

def modify_episode_json():
    """3.all_complete_data_filtered.json → all_complete_data_filtered_5actions.json"""
    import json
    file = 'data/datasets/minavbench/train_complete_data_iter2_special_token.json'
    data = json.load(open(file, 'r'))
    for d in data:
        d['action'] = [4 if a==6 else a for a in d['action']]
        # if '-1' in d['id']:
        #     d['conversations'][1]['value'] = d['conversations'][1]['value'].replace('. Therefore, I should [NAV]', '. The goal is near, I need to approach it and stop. Therefore, I should [NAV]') # TODO: 改
    with open(file, 'w') as f:
        json.dump(data, f)

import copy
import glob
from tqdm import tqdm
import numpy as np

def create_aug_data_stop(split='train', chunk_no=0, num_chunks=1):
    """1.1 最后8步数据增强，-8到-1，-7到-1，..."""
    audio_mapping = json.load(open('data/datasets/minavbench/metadata/noun_dict.json', 'r'))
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

    def make_data_complete(simple_data, scene_id, episode_id, split_dir='episodes'):
        prompt_template = "Task: The instruction guides you through landmarks to reach the final target object. Based on the current observation and historical observations, infer the direction of the landmark or target object relative to your position, and plan your next action.\n <p>Instruction: {instruction}</p>\n <p>Current RGB Observation: <image></p>."
        complete_data = {
            'id': simple_data['id'],
            'conversations': simple_data['conversations'],
            'action': simple_data['action'],
        }
        if 'image' in simple_data:
            images = simple_data['image']
            images[-1] = os.path.join(split_dir, scene_id, episode_id, 'rgb', images[-1]) # 最后一个是obs
            for i in range(len(images)-1):  # 前面是image-goal
                images[i] = os.path.join('goal_images', scene_id, images[i])
            complete_data['image'] = images
        if 'audio' in simple_data:
            complete_data['audio'] = simple_data['audio']
            complete_data['reverb'] = os.path.join(split_dir, scene_id, episode_id, 'audio_1', simple_data['reverb'])
            prompt_template += "\n <p>Current Audio Observation: <audio></p>."
        if 'video' in simple_data:
            final_frame_idx = int(simple_data['video'][0].split('.')[0])
            complete_data['video'] = [os.path.join(split_dir, scene_id, episode_id, 'rgb', f'{i}.png') for i in range(final_frame_idx+1)]
            prompt_template += "\n <p>History Observation: <video></p>."
        prompt = prompt_template.format(instruction=simple_data['conversations'][0]['value'])
        complete_data['conversations'][0]['value'] = prompt
        return complete_data
    
    def check_valid(data, dataset_dir='data/datasets/minavbench', audio_dir='data/datasets/minavbench/audio'):
        if 'audio' in data and not os.path.exists(os.path.join(audio_dir, data['audio'])):
            print(f"Invalid audio path: {data['audio']}")
            return False
        if 'reverb' in data and not os.path.exists(os.path.join(dataset_dir, data['reverb'])):
            print(f"Invalid reverb path: {data['reverb']}")
            return False
        if 'image' in data:
            for image_file in data['image']:
                if not os.path.exists(os.path.join(dataset_dir, image_file)):
                    print(f"Invalid image path: {image_file}")
                    return False
        if 'video' in data:
            for frame_file in data['video']:
                if not os.path.exists(os.path.join(dataset_dir, frame_file)):
                    print(f"Invalid video path: {frame_file}")
                    return False
        return True
    
    all_simple_data = []
    all_complete_data = []
    CoT_template = "Currently, I need to find the {i_th} {goal_type}: {modality_info}. Based on my current observation, the {goal_type} is to my {direction}. "
    i_th_text = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth']
    if split == 'train':
        dataset_dir = 'data/datasets/minavbench/episodes'
        split_dir = 'episodes'
    else:
        dataset_dir = 'data/datasets/minavbench/val'
        split_dir = 'val'
    all_scenes = sorted(os.listdir(dataset_dir))
    for scene_id in tqdm(all_scenes[chunk_no::num_chunks]):
        episode_num = 0
        for episode_id in tqdm(os.listdir(os.path.join(dataset_dir, scene_id))):
            episode_file = os.path.join(dataset_dir, scene_id, episode_id, 'episode.json')
            if not os.path.exists(episode_file):
                continue
            if episode_num > 10 and split == 'val':
                break
            episode_num += 1
            episode_info = json.load(open(episode_file, 'r'))
            steps = len(episode_info['steps'])
            gt_actions = [episode_info['steps'][i]['action'] for i in range(steps)]
            gt_actions = [4 if (action==0 and i!=steps-1) else action for i, action in enumerate(gt_actions)] ## NEW: 4，表示找到landmark
            for chunk_id in range(steps-8, steps): #  ## NEW
                curr_range = (chunk_id-8, chunk_id) # 当前obs
                next_range = (chunk_id, min(chunk_id+8, steps)) # 预测下一步action
                goals_num = len(episode_info['goals']) # 3
                if chunk_id == 0:
                    curr_stage = 0
                    direction = episode_info['instruction'].split('{', 1)[1].split('}')[0]
                else:
                    curr_step_info = episode_info['steps'][chunk_id-1] # steps[7]中的信息表示执行了steps[7]['action']后的状态
                    curr_stage = min(curr_step_info['stage'], goals_num-1) # 0, 1, 2
                    direction = get_direction(curr_step_info['DoG'])
                i_th = i_th_text[curr_stage] if curr_stage+1 < goals_num else 'final'
                goal_type = 'landmark' if curr_stage+1 < goals_num else 'goal object'
                answer = CoT_template.format(
                    i_th=i_th, 
                    goal_type=goal_type, 
                    modality_info=process_modality_info(episode_info['goals'][curr_stage]),
                    direction=direction
                ) + "Therefore, I should [NAV]"
                answer = answer.replace("...", "!@#").replace("..", ".").replace("!@#", "...")
                ## simple方便轻量存储
                images = []
                for goal in episode_info['goals']:
                    if goal['modality'] == 'image':
                        obj_id = goal['object_id']
                        goal_state = goal['modality_info'][0]
                        search_txt = f"fc{goal_state['frame_coverage']:.3f}_s{goal_state['clip_score']:.3f}_cs{goal_state['cropped_clip_score']:.3f}"
                        image = glob.glob(f'data/datasets/minavbench/goal_images/{scene_id}/{obj_id}/*{search_txt}.png')[0].replace(f'data/datasets/minavbench/goal_images/{scene_id}/', '')
                        images.append(image)
                images.append(f'{curr_range[1]}.png')
                simple_data = {
                    "id": f"{scene_id}_{episode_id}_{chunk_id}",
                    "conversations": [
                        {'from': 'human', 'value': episode_info['instruction_final']},
                        {'from': 'gpt', 'value': answer},
                    ],
                    "video": [f'{curr_range[1]-1}.png'],
                    "image": images,
                    "action": [gt_actions[i] for i in range(*next_range)],
                }
                audio_goal = [item for item in episode_info['goals'] if item.get("modality") == "audio"]
                if len(audio_goal) > 0:
                    audio = audio_goal[0]["modality_info"].replace("data/datasets/minavbench/audio/", "")
                    reverb = f'{curr_range[1]}.npy'
                    simple_data["audio"] = audio
                    simple_data["reverb"] = reverb
                # 第一个chunk
                if chunk_id == 0:
                    del simple_data["video"]
                # 最后一个chunk{'from': 'gpt', 'value': 'Currently, I need to find the final goal object: desk. Based on my current observation, the goal object is to my left front. Therefore, I should [NAV]'}
                if chunk_id+8 >= steps:
                    simple_data["id"] = f"{scene_id}_{episode_id}_-1_-{steps-chunk_id}" ## NEW
                    diff = 8 - (steps - chunk_id)
                    simple_data["action"] += [0] * diff # 补全8步
                    if simple_data["action"][0] == 0:
                        simple_data['conversations'][1]['value'] = simple_data['conversations'][1]['value'].replace("Therefore, I should [NAV]", "I have reached the goal and should stop. Therefore, I should [NAV]")
                    else:
                        simple_data['conversations'][1]['value'] = simple_data['conversations'][1]['value'].replace("Therefore, I should [NAV]", "The goal is near, I need to approach it and stop. Therefore, I should [NAV]")
                ## 转成完整数据
                complete_data = make_data_complete(copy.deepcopy(simple_data), scene_id, episode_id) ## NEW
                ## 检查有效性
                if check_valid(complete_data):
                    all_simple_data.append(simple_data)
                    all_complete_data.append(complete_data)
    print(f"Total data: {len(all_simple_data)}")
    # with open(f'data/datasets/minavbench/{split}_simple_data.json', 'w') as f:
    #     json.dump(all_simple_data, f)
    with open(f'data/datasets/minavbench/{split}_stop_aug_data_{chunk_no}_{num_chunks}.json', 'w') as f:
        json.dump(all_complete_data, f)

    frames_upbound = 50
    images_upbound = 3
    seq_lengths = [400 + 577*d['conversations'][0]['value'].count('<image>') + len(d.get('video', []))*3426/100 for d in all_complete_data] # 输给LLM的序列长度
    seq_lengths_upbound = [400 + 577*min(d['conversations'][0]['value'].count('<image>'),3) + min(len(d.get('video', [])),frames_upbound)*3426/100 for d in all_complete_data] # 输给LLM的序列长度
    print(f"Max seq length: {max(seq_lengths)} || {len([l for l in seq_lengths if l>4096])} samples exceed 4096 tokens.")
    print(f"Max seq length upbound: {max(seq_lengths_upbound)} || {len([l for l in seq_lengths_upbound if l>4096])} samples exceed 4096 tokens.")

def create_minavbench_train_subset():
    import os
    import gzip
    import json

    def copy_first_10_episodes(source_dir, target_dir):
        # 确保目标目录存在
        os.makedirs(target_dir, exist_ok=True)
        
        # 遍历源目录下的所有文件
        for filename in tqdm(os.listdir(source_dir)):
            if filename.endswith('.json.gz'):
                source_file_path = os.path.join(source_dir, filename)
                target_file_path = os.path.join(target_dir, filename)
                
                # 读取源文件
                with gzip.open(source_file_path, 'rt', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 保留前10个episodes
                if 'episodes' in data and len(data['episodes']) > 10:
                    data['episodes'] = data['episodes'][:10]
                
                # 写入目标文件
                with gzip.open(target_file_path, 'wt', encoding='utf-8') as f:
                    json.dump(data, f)

    # 调用函数
    source_directory = 'data/datasets/diff_bench/train/content'
    target_directory = 'data/datasets/diff_bench/val/content'
    copy_first_10_episodes(source_directory, target_directory)

def replace_audio_token_to_noun_in_episode():
    """把episode.json中的instruction_final中的<audio>替换成文本描述"""
    episode_root = 'data/datasets/minavbench/val_seen'
    scenes = os.listdir(episode_root)
    audio_mapping = json.load(open('data/datasets/minavbench/metadata/noun_dict.json', 'r'))
    audio_mapping = {k: v["noun_phrase"] for k, v in audio_mapping.items()}
    failed_epsiode = []
    for scene in tqdm(scenes):
        episode_files = glob.glob(f"{episode_root}/{scene}/**/episode.json")
        for episode_file in episode_files:
            episode = json.load(open(episode_file, 'r'))
            audio_goal = [(i, item) for i, item in enumerate(episode["goals"]) if item["modality"] == "audio"]
            if len(audio_goal) == 0:
                continue
            audio_goal_index = audio_goal[0][0]
            audio_goal = audio_goal[0][1]
            audio_file = audio_goal['modality_info'].replace("data/datasets/minavbench/", "")
            if not os.path.exists(audio_goal['modality_info']):
                audio_dir = os.path.dirname(audio_goal['modality_info'])
                another_audio = random.choice(glob.glob(f"{audio_dir}/*"))
                episode['goals'][audio_goal_index]['modality_info'] = another_audio
                audio_file = another_audio.replace("data/datasets/minavbench/", "")
            try:
                noun_phrase = audio_mapping[audio_file]
                assert "<audio>" in episode["instruction_final"]
                episode["instruction_final"] = episode["instruction_final"].replace("<audio>", noun_phrase).replace("...", "!@#").replace("..", ".").replace("!@#", "...")
                with open(episode_file, 'w') as f:
                    json.dump(episode, f)
                print(f"Replace {noun_phrase} in {episode_file}")
            except:
                failed_epsiode.append(episode_file)
    print(f"Failed episodes: {failed_epsiode}")

from PIL import Image
def distill_goal_images_from_image_goals(args):
    """从image_goals目录下的图(rgb-crop-mask)提取rgb到goal_images，同名"""
    image_goals = 'data/datasets/minavbench/image_goals'
    goal_images = 'data/datasets/minavbench/goal_images'
    scenes = [scene for scene in os.listdir(image_goals) if not scene.endswith('_lang')] 
    scenes = sorted(scenes)[args.chunk_id::args.num_chunks]
    for scene in tqdm(scenes):
        if scene.endswith('_lang'):
            continue
        os.makedirs(os.path.join(goal_images, scene), exist_ok=True)
        for obj in tqdm(os.listdir(os.path.join(image_goals, scene))):
            origin_obj_dir = os.path.join(image_goals, scene, obj)
            target_obj_dir = os.path.join(goal_images, scene, obj)
            os.makedirs(target_obj_dir, exist_ok=True)
            for img_file in glob.glob(f"{origin_obj_dir}/*.png"):
                origin_img = Image.open(img_file)
                target_img = origin_img.crop((0, 0, 512, 512))
                target_img_file = img_file.replace("image_goals", "goal_images")
                target_img.save(target_img_file)

def match_episode_jsongz_with_json(split='val'):
    """ create a mapping file {'jsongz_id': 'json_id'} """
    jsongz_dir = f'data/datasets/diff_bench/{split}/content'
    json_dir = f'data/datasets/minavbench/{split}'
    if split == 'train':
        json_dir = 'data/datasets/minavbench/episodes'
    mapping = {scene: dict() for scene in os.listdir(json_dir)}
    for scene in tqdm(sorted(os.listdir(json_dir))):
        jsongz_data = json.load(gzip.open(os.path.join(jsongz_dir, f'{scene}.json.gz'), 'rt', encoding='utf-8'))['episodes']
        json_data = sorted(
            [json.load(open(file, 'r')) for file in glob.glob(f"{json_dir}/{scene}/*/episode.json")],
            key=lambda x: int(x['episode_id'])
        )
        print(f"scene: {scene}, jsongz_data: {len(jsongz_data)}, json_data: {len(json_data)}")
        assert len(jsongz_data) == len(json_data)
        # for json_d, jsongz_d in zip(json_data, jsongz_data):
        #     assert json_d['goals'] == jsongz_d['objs']
        #     assert json_d['start_position'] == jsongz_d['start_position']
        #     assert json_d['start_rotation'] == jsongz_d['start_rotation']
        #     mapping[scene][str(json_d['episode_id'])] = str(jsongz_d['episode_id'])
        for jsongz_d in jsongz_data:
            for json_d in json_data:
                if jsongz_d['objs'] == json_d['goals'] and jsongz_d['start_position'] == json_d['start_position'] and jsongz_d['start_rotation'] == json_d['start_rotation'] and jsongz_d['instruction'] == json_d['instruction_final']:
                    mapping[scene][str(jsongz_d['episode_id'])] = str(json_d['episode_id'])
                    break
        assert(len(mapping[scene]) == len(jsongz_data))
    with open(f'data/datasets/minavbench/{split}_episode_id_mapping.json', 'w') as f:
        json.dump(mapping, f)
    print('111')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--chunk_id", type=int, default=0, help="0, 1, ..., num_chunks-1")
    parser.add_argument("-n", "--num_chunks", type=int, default=20)
    parser.add_argument("-d", "--dir", type=str, default="data/datasets/instruction_0.18")
    args = parser.parse_args()

    # statistic_episode()
    # integrate_audio_path(args)
    # pack_episode()
    # change_audio_npy_name()

    # convert_audio_to_noun_phrase()
    # create_episode_for_llm_json('train', 8, 16)
    # create_aug_data_stop('train', args.chunk_id, args.num_chunks)
    # create_minavbench_train_subset()
    # statistic_episode_from_json()
    # replace_audio_token_to_noun_in_episode()
    remove_unreasonable_episode(data_file='data/datasets/minavbench/train_complete_data_iter8_chunk1.json')
    # modify_episode_json()
    # distill_goal_images_from_image_goals(args)

    # match_episode_jsongz_with_json('train')

    # all_data=json.load(open('data/datasets/minavbench/all_complete_data.json', 'r'))
    # fd =[d for d in all_data if not(d['conversations'][0]['value'].count('<image>') == len(d['image']) and d['conversations'][0]['value'].count('<video>') == int('video' in d) and d['conversations'][0]['value'].count('<audio>') == int('audio' in d))]
