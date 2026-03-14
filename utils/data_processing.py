import glob
import json
import os
import math
import random
import copy
import re
from tabnanny import check

import pandas as pd
from PIL import Image
import io

import cv2
import soundfile as sf
import pandas as pd
import numpy as np
from tqdm import tqdm


def get_mask_from_json(json_path, img):
    try:
        with open(json_path, "r") as r:
            anno = json.loads(r.read())
    except:
        with open(json_path, "r", encoding="cp1252") as r:
            anno = json.loads(r.read())

    inform = anno["shapes"]
    comments = anno["text"]
    is_sentence = anno["is_sentence"]

    height, width = img.shape[:2]

    ### sort polies by area
    area_list = []
    valid_poly_list = []
    for i in inform:
        label_id = i["label"]
        points = i["points"]
        if "flag" == label_id.lower():  ## meaningless deprecated annotations
            continue

        tmp_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.polylines(tmp_mask, np.array([points], dtype=np.int32), True, 1, 1)
        cv2.fillPoly(tmp_mask, np.array([points], dtype=np.int32), 1)
        tmp_area = tmp_mask.sum()

        area_list.append(tmp_area)
        valid_poly_list.append(i)

    ### ground-truth mask
    sort_index = np.argsort(area_list)[::-1].astype(np.int32)
    sort_index = list(sort_index)
    sort_inform = []
    for s_idx in sort_index:
        sort_inform.append(valid_poly_list[s_idx])

    mask = np.zeros((height, width), dtype=np.uint8)
    for i in sort_inform:
        label_id = i["label"]
        points = i["points"]

        if "ignore" in label_id.lower():
            label_value = 255  # ignored during evaluation
        else:
            label_value = 1  # target

        cv2.polylines(mask, np.array([points], dtype=np.int32), True, label_value, 1)
        cv2.fillPoly(mask, np.array([points], dtype=np.int32), label_value)

    return mask, comments, is_sentence

def check_audio_file_valid(file_path):
    if file_path is None:
        return True
    return os.path.exists(file_path)
    try:
        if os.path.getsize(file_path) < 1000: ## too small
            print(f"File {file_path} is too small.")
            return False

        data, sample_rate = sf.read(file_path)
        
        # 空音频
        if len(data) == 0:
            # print(f"File {file_path} is empty.")
            return False
        
        return True

    except FileNotFoundError as e:
        # print(f"File {file_path} not exists.")
        return False

    except Exception as e:
        # print(f"File {file_path} is corrupted or cannot be decoded: {e}")
        return False
    
def check_image_files_valid(file_path):
    return os.path.exists(file_path)

def combine_json(json_file_list, output_path):
    # combine
    combined_data = []
    for json_file in json_file_list:
        with open(json_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
            combined_data.extend(data)  # 将当前文件的数据合并到列表中

    # shuffle and save
    np.random.shuffle(combined_data)
    with open(output_path, 'w') as f:
        json.dump(combined_data, f, indent=4)

    print(f"Successfully combined JSON files into {output_path} ({len(combined_data)} samples)")

def split_json(json_file, output_file_list, split_ratio=None, split_num=None, shuffle=False):
    with open(json_file, 'r', encoding='utf-8') as file:
        data = json.load(file)
    if shuffle:
        np.random.shuffle(data)
    
    if split_ratio is not None:
        split_num = [int(len(data) * ratio) for ratio in split_ratio]
    elif split_num is not None:
        split_num = split_num
    else:
        raise ValueError("split_ratio or split_num must be provided.")
    
    if sum(split_num) != len(data):
        split_num[0] += len(data) - sum(split_num)

    flag = 0
    for output_file, num in zip(output_file_list, split_num):
        with open(output_file, 'w') as f:
            json.dump(data[flag: flag+num], f, indent=4)
        print(f"Successfully split {num} samples to {output_file}")
        flag += num
    assert flag == len(data), "The sum of split_num must be equal to the length of data."

def convert_audiocaps(csv_path, output_path, split, prefix_path="data/Audio/"): # id prefix: 4
    header_names = ["audiocap_id", "youtube_id", "start_time", "caption"]
    df = pd.read_csv(csv_path, header=0, names=header_names)
    
    annotations = []
    file_path_mapping = dict() 
    if split=="train":
        for root, dirs, files in os.walk(os.path.join(prefix_path,"AudioCaps/train")):
            for file in files:
                path = os.path.join(root, file).split(prefix_path)[1]
                file_path_mapping[file.split(".")[0]] = path

    # 遍历CSV的每一行数据
    for index, row in tqdm(df.iterrows(), total=len(df), desc=split):
        if split=="train":
            audio_file = file_path_mapping[str(row['audiocap_id'])]
        else:
            audio_file = f"AudioCaps/{split}/{row['audiocap_id']}.wav"
        if not check_audio_file_valid(os.path.join(prefix_path, audio_file)):
            continue
        caption = row['caption']
        annotation = {
            "id": f"4_{row['audiocap_id']}",
            "conversations": [
                {"from": "human", "value": "<audio>"},
                {"from": "gpt", "value": caption}
            ],
            "audio": audio_file
        }
        annotations.append(annotation)
    
    with open(output_path, 'w') as f:
        json.dump(annotations, f, indent=4)

    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mAudioCaps:{len(annotations)}/{len(df)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def convert_clotho(csv_path, output_path, split, prefix_path="data/Audio/"): # id prefix: 5
    header_names = ["file_name","caption_1","caption_2","caption_3","caption_4","caption_5"]
    df = pd.read_csv(csv_path, header=0, names=header_names)
    
    annotations = []

    # 遍历CSV的每一行数据
    for index, row in tqdm(df.iterrows(), total=len(df), desc=split):
        for i in range(5):
            audio_file = f"clotho/{split}/{row['file_name']}"
            if not check_audio_file_valid(os.path.join(prefix_path, audio_file)):
                continue
            caption = row[f'caption_{i+1}']
            annotation = {
                "id": f"5_{index * 5 + i}",
                "conversations": [
                    {"from": "human", "value": "<audio>"},
                    {"from": "gpt", "value": caption}
                ],
                "audio": audio_file
            }
            annotations.append(annotation)
    
    with open(output_path, 'w') as f:
        json.dump(annotations, f, indent=4)

    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mClotho:{len(annotations)}/{len(df)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def convert_wavcaps(json_path, output_path, split, prefix_path="data/Audio/"): # id prefix: 0, 1, 2, 3
    splits = ['AudioSet_SL_flac', 'BBC_Sound_Effects_flac', 'FreeSound_flac', 'SoundBible_flac']
    assert split in splits, f"Split {split} is not supported. Supported splits are {splits}"
    split_id = splits.index(split)
    raw_data = json.load(open(json_path, 'r'))["data"]
    annotations = []
    for data in tqdm(raw_data, desc=split):
        audio_file = f"WavCaps/waveforms/{split}/{data['id']}.flac".replace(".wav", "")
        if not check_audio_file_valid(os.path.join(prefix_path, audio_file)):
            continue
        annotation = {
            "id": f"{split_id}_{data['id']}",
            "conversations": [
                {"from": "human", "value": "<audio>"},
                {"from": "gpt", "value": data['caption']}
            ],
            "audio": audio_file
        }
        annotations.append(annotation)
    
    with open(output_path, 'w') as f:
        json.dump(annotations, f, indent=4)
    
    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mWavCaps:{len(annotations)}/{len(raw_data)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def convert_spatialsoundqa(json_path, output_path, split, prefix_path="data/Audio/"): # id prefix: [6-9]_[1-3]
    splits = ['stage1_train', 'stage2_train', 'stage3_train', 'stage1_eval', 'stage2_eval', 'stage3_eval']
    assert split in splits, f"Split {split} is not supported. Supported splits are {splits}"
    id_prefix_mapping = {'MIXUP_SINGLE_CLASSIFICATION': 6, 'MIXUP_SINGLE_DOA': 7, 'CLASSIFICATION': 8, 'DOA': 9}
    split_id = splits.index(split)
    raw_data = json.load(open(json_path, 'r'))["data"]
    annotations = []
    if not split.startswith("stage3"):
        for data in tqdm(raw_data, desc=split):
            audio_file = f"SpatialAudio/SpatialSoundQA/AudioSet/{data['audio_id']}.wav"
            audio_file2 = f"SpatialAudio/SpatialSoundQA/AudioSet/{data['audio_id2']}.wav" if data['audio_id2'] is not None else None
            reverb_file = f"SpatialAudio/SpatialSoundQA/mp3d_reverb/binaural/{data['reverb_id']}"
            reverb_file2 = f"SpatialAudio/SpatialSoundQA/mp3d_reverb/binaural/{data['reverb_id2']}" if data['reverb_id2'] is not None else None
            if "DOA" not in data['question_type']:
                continue
            if audio_file2 is None:
                if not check_audio_file_valid(os.path.join(prefix_path, audio_file)):
                    continue
            else:
                if not (check_audio_file_valid(os.path.join(prefix_path, audio_file)) and check_audio_file_valid(os.path.join(prefix_path, audio_file2))):
                    continue
            annotation = {
                "id": f"{id_prefix_mapping[data['question_type']]}_{split_id}_{data['question_id']}",
                "conversations": [
                    {"from": "human", "value": "<audio>\n"+data['question']},
                    {"from": "gpt", "value": data['answer']}
                ],
                "audio": audio_file,
                "audio2": audio_file2,
                "reverb": reverb_file,
                "reverb2": reverb_file2
            }
            annotations.append(annotation)
    else:
        for data in tqdm(raw_data, desc=split):
            audio_file = f"SpatialAudio/SpatialSoundQA/AudioSet/{data['audio_id']}.wav"
            audio_file2 = f"SpatialAudio/SpatialSoundQA/AudioSet/{data['audio_id2']}.wav" if data['audio_id2'] is not None else None
            reverb_file = f"SpatialAudio/SpatialSoundQA/mp3d_reverb/binaural/{data['reverb_id']}"
            reverb_file2 = f"SpatialAudio/SpatialSoundQA/mp3d_reverb/binaural/{data['reverb_id2']}" if data['reverb_id2'] is not None else None
            if data['question_type'] in ['DOA', 'MIXUP_NONBINARY_DISTANCE', 'MIXUP_SINGLE_DOA']:
                continue
            if audio_file2 is None:
                if not check_audio_file_valid(os.path.join(prefix_path, audio_file)):
                    continue
            else:
                if not (check_audio_file_valid(os.path.join(prefix_path, audio_file)) and check_audio_file_valid(os.path.join(prefix_path, audio_file2))):
                    continue
            # 6：保留原QA
            if data['question_type'] in ['CLASSIFICATION', 'MIXUP_NONBINARY_DIRECTION', 'MIXUP_NONBINARY_SOURCE', 'MIXUP_SINGLE_CLASSIFICATION']:
                prefix_id = 6
                question = data['question']
                answer = data['answer']
            # 7：换成multi-choice QA
            elif data['question_type'] in ['MIXUP_DIRECTION', 'MIXUP_DISTANCE_BOTH']:
                prefix_id = 7
                question = f"{data['question']}\nA. Yes\nB. No."
                answer = "A. Yes." if data['answer'].lower() == "yes" else "B. No."
            annotation = {
                "id": f"{prefix_id}_{split_id}_{data['question_id']}",
                "conversations": [
                    {"from": "human", "value": "<audio>\n"+question},
                    {"from": "gpt", "value": answer}
                ],
                "audio": audio_file,
                "audio2": audio_file2,
                "reverb": reverb_file,
                "reverb2": reverb_file2
            }
            annotations.append(annotation)

    with open(output_path, 'w') as f:
        json.dump(annotations, f)
    
    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mWavCaps:{len(annotations)}/{len(raw_data)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def convert_anno_format(dataset, split="all"):
    """
    csv: file_name,caption_1,caption_2,caption_3,caption_4,caption_5
    Convert the annotation to following format in json format:
    [
        {
            "id": "028CE",
            "conversations": [
                {
                    "from": "human",
                    "value": "<audio>\nWhat is the sound of this audio?"
                },
                {
                    "from": "gpt",
                    "value": "This audio is the sound of a motorcycle engine starting."
                }
            ],
            "video": "academic_source/Charades/028CE.mp4", # as needed
            "audio": "SpatialAudio/SpatialSoundQA/AudioSet/eval/audio/Y_2tcUF_4WBU.wav", # as needed
            "reverb": "SpatialAudio/SpatialSoundQA/mp3d_reverb/binaural/1LXtFkjw3qL/0.npy" # as needed
        },
        ...
    ]
    """
    dataset_dict = {
        "clotho": {
            "splits":{
                "development":{
                    "raw_file": "data/Audio/clotho/clotho_captions_development.csv",
                    "formatted_file": "data/Audio/clotho/clotho_captions_development.json"
                },
                "evaluation":{
                    "raw_file": "data/Audio/clotho/clotho_captions_evaluation.csv",
                    "formatted_file": "data/Audio/clotho/clotho_captions_evaluation.json"
                }
            },
            "convert_func": convert_clotho
        },
        "audiocaps": {
            "splits":{
                "train":{
                    "raw_file": "data/Audio/AudioCaps/train.csv",
                    "formatted_file": "data/Audio/AudioCaps/train.json"
                },
                "val":{
                    "raw_file": "data/Audio/AudioCaps/val.csv",
                    "formatted_file": "data/Audio/AudioCaps/val.json"
                },
                "test":{
                    "raw_file": "data/Audio/AudioCaps/test.csv",
                    "formatted_file": "data/Audio/AudioCaps/test.json"
                }
            },
            "convert_func": convert_audiocaps
        },
        "wavcaps": {
            "splits":{
                "AudioSet_SL_flac":{
                    "raw_file": "data/Audio/WavCaps/json_files/as_final.json",
                    "formatted_file": "data/Audio/WavCaps/AudioSet_SL_flac.json"
                },
                "BBC_Sound_Effects_flac":{
                    "raw_file": "data/Audio/WavCaps/json_files/bbc_final.json",
                    "formatted_file": "data/Audio/WavCaps/BBC_Sound_Effects_flac.json"
                },
                "FreeSound_flac":{
                    "raw_file": "data/Audio/WavCaps/json_files/fsd_final.json",
                    "formatted_file": "data/Audio/WavCaps/FreeSound_flac.json"
                },
                "SoundBible_flac":{
                    "raw_file": "data/Audio/WavCaps/json_files/sb_final.json",
                    "formatted_file": "data/Audio/WavCaps/SoundBible_flac.json"
                }
            },
            "convert_func": convert_wavcaps
        },
        "spatialsoundqa": {
            "splits":{
                "stage1_train":{
                    "raw_file": "data/Audio/SpatialAudio/SpatialSoundQA/closed-end/stage1-clsdoa/train.json",
                    "formatted_file": "data/Audio/SpatialAudio/SpatialSoundQA/train_stage1.json"
                },
                "stage2_train":{
                    "raw_file": "data/Audio/SpatialAudio/SpatialSoundQA/closed-end/stage2-single/train.json",
                    "formatted_file": "data/Audio/SpatialAudio/SpatialSoundQA/train_stage2.json"
                },
                "stage3_train":{
                    "raw_file": "data/Audio/SpatialAudio/SpatialSoundQA/closed-end/stage3-mixup/train.json",
                    "formatted_file": "data/Audio/SpatialAudio/SpatialSoundQA/train_stage3.json"
                },
            },
            "convert_func": convert_spatialsoundqa
        },
        "llava-next": {
            "splits":{
                "all": {
                    "raw_file": "data/LLaVA-NeXT-Data/llava_next_raw_format/llava_next_raw_format_processed.json",
                    "formatted_file": "data/LLaVA-NeXT-Data/all.json"
                }
            },
            "convert_func": convert_llava_next_200k
        },
        "llava-recap-118k": {
            "splits":{
                "all": {
                    "raw_file": "data/LLaVA-ReCap-118K/data/*.json",
                    "formatted_file": "data/LLaVA-ReCap-118K/all.json"
                }
            },
            "convert_func": convert_llava_recap_118k
        },
        "m4-instruct": {
            "splits":{
                "all_image": {
                    "raw_file": "data/M4-Instruct-Data/m4_instruct_annotations.json",
                    "formatted_file": "data/M4-Instruct-Data/all.json"
                }
            },
            "convert_func": convert_m4_instruct
        },
        "llava-video": {
            "splits":{
                "qa": {
                    "raw_file": "data/LLaVA-Video-178K/*academic*/*qa*.json",
                    "formatted_file": "data/LLaVA-Video-178K/all_qa.json"
                },
                "caption": {
                    "raw_file": "data/LLaVA-Video-178K/*academic*/*cap*.json",
                    "formatted_file": "data/LLaVA-Video-178K/all_caption.json"
                }
            },
            "convert_func": convert_llava_video
        }
    }

    if dataset not in dataset_dict:
        raise ValueError(f"Dataset {dataset} is not supported. Supported datasets are {list(dataset_dict.keys())}")
    func = dataset_dict[dataset]["convert_func"]
    if split != "all":
        splits_info = {split: dataset_dict[dataset]["splits"][split]}
    else:
        splits_info = dataset_dict[dataset]["splits"]
    for split, split_info in splits_info.items():
        raw_file = split_info["raw_file"]
        formatted_file = split_info["formatted_file"]
        func(raw_file, formatted_file, split)

def filter_too_large_file(json_file, threshold=[0, 100], key='audio', prefix_path="data/"):
    json_data = json.load(open(json_file, 'r'))
    filtered_data = []
    if isinstance(json_data[0][key], str):
        files = set([os.path.join(prefix_path, data[key]) for data in json_data])
    elif isinstance(json_data[0][key], list):
        files = set([os.path.join(prefix_path, file) for data in json_data for file in data[key]])
    files_sizes = [(file, os.path.getsize(file)/1e6) for file in tqdm(files)] # MB
    filtered_file = [file for file, size in files_sizes if size > threshold[1] or size < threshold[0]]
    
    final_data = [data for data in json_data if os.path.join(prefix_path, data[key]) not in filtered_file]
    if len(filtered_file) != 0:
        with open(json_file, 'w') as f:
            json.dump(final_data, f)
    print(f"Successfully filtered {len(filtered_file)} too large files in {json_file}")

def construct_s2_audio_dataset(split='train', num_reverb_per_audio=3):
    def fetch_spatial_targets(reverb_item):
        sensor_position = np.array([float(i) for i in reverb_item['sensor_position'].split(',')])
        source_position = np.array([float(i) for i in reverb_item['source_position'].split(',')])
        distance = np.linalg.norm(sensor_position - source_position)
        distance = round(distance * 2) # 21 classes
        
        # NOTE: pay attention to the coordinate system
        dx = source_position[0] - sensor_position[0] # LEFT-RIGHT
        dy = source_position[1] - sensor_position[1] # UP-DOWN
        dz = source_position[2] - sensor_position[2] # FRONT-BACK

        left_right = "left" if dx < 0 else "right"
        front_behind = "front" if dz < 0 else "behind"
        above_below = "above" if dy > 0 else "below"

        azimuth_degrees = math.degrees(math.atan2(-dz, dx)) # degree
        azimuth_degrees = (round(azimuth_degrees) + 360) % 360 # [-180, -0] -- > [+180, +360]; [0, 180] --> [0, +180]
        elevation_degrees = math.degrees(math.atan(dy / math.sqrt(dx**2 + dz**2))) # degree
        elevation_degrees = (round(elevation_degrees) + 90) % 180 # [-90, 90] --> [0, 179], need reverse

        spaital_targets = { 
            "dis": distance,
            "doa": [azimuth_degrees, elevation_degrees],
            "dx_dy_dz": [f'{dx:.2f}', f'{dy:.2f}', f'{dz:.2f}'],
            "label": f"{left_right}, {front_behind}, {above_below}" # "left/right, front/behind, below/above"
        }   
        return spaital_targets

    audio_json = json.load(open(f'data/Audio/{split}.json', 'r'))
    reverb_json = json.load(open('data/Audio/SpatialAudio/SpatialSoundQA/mp3d_reverb/train_reverberation.json', 'r'))['data']
    new_data = []
    for i, item in tqdm(enumerate(audio_json)):
        for j in range(num_reverb_per_audio):
            new_item = copy.deepcopy(item)
            reverb_item = random.choice(reverb_json)
            spatial_targets = fetch_spatial_targets(reverb_item)
            answer = item['conversations'][1]['value']
            if answer.endswith('.'):
                answer = answer[:-1]
            new_item['conversations'][1]['value'] = answer + ". The sound comes from the " + spatial_targets['label'] + "."
            new_item['reverb'] = f'SpatialAudio/SpatialSoundQA/mp3d_reverb/binaural/{reverb_item["fname"]}'
            new_item['metadata'] = {'doa': spatial_targets['doa'], 'dis': spatial_targets['dis']}
            new_data.append(new_item)

    with open(f'data/Audio/{split}_s2.json', 'w') as f:
        json.dump(new_data, f, indent=4)

def construct_freesound_audio_dataset(num_reverb_per_audio=3):
    def fetch_spatial_targets(reverb_item):
        sensor_position = np.array([float(i) for i in reverb_item['sensor_position'].split(',')])
        source_position = np.array([float(i) for i in reverb_item['source_position'].split(',')])
        distance = np.linalg.norm(sensor_position - source_position)
        distance = round(distance * 2) # 21 classes
        
        # NOTE: pay attention to the coordinate system
        dx = source_position[0] - sensor_position[0] # LEFT-RIGHT
        dy = source_position[1] - sensor_position[1] # UP-DOWN
        dz = source_position[2] - sensor_position[2] # FRONT-BACK

        left_right = "left" if dx < 0 else "right"
        front_behind = "front" if dz < 0 else "behind"
        above_below = "above" if dy > 0 else "below"

        azimuth_degrees = math.degrees(math.atan2(-dz, dx)) # degree
        azimuth_degrees = (round(azimuth_degrees) + 360) % 360 # [-180, -0] -- > [+180, +360]; [0, 180] --> [0, +180]
        elevation_degrees = math.degrees(math.atan(dy / math.sqrt(dx**2 + dz**2))) # degree
        elevation_degrees = (round(elevation_degrees) + 90) % 180 # [-90, 90] --> [0, 179], need reverse

        spaital_targets = { 
            "dis": distance,
            "doa": [azimuth_degrees, elevation_degrees],
            "dx_dy_dz": [f'{dx:.2f}', f'{dy:.2f}', f'{dz:.2f}'],
            "label": f"{left_right}, {front_behind}, {above_below}" # "left/right, front/behind, below/above"
        }   
        return spaital_targets

    audio_json = json.load(open('data/Audio/S2Audio/category_to_audios_mapping.json', 'r'))
    reverb_json = json.load(open('data/Audio/SpatialAudio/SpatialSoundQA/mp3d_reverb/train_reverberation.json', 'r'))['data']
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
                    audio_list.append({
                        "audio": matched_files[0].replace(prefix_path, ''),
                        "metadata": {
                            "category": category,
                            "keyword": keyword,
                            "duration": round(audio_item['duration'], 2)
                        }
                    })
    
    # construct qa data
    candidate_questions = [
        "<audio>\nWhat is the sound source of this audio?",
        "<audio>\nGive me a brief description of the audio.",
        "<audio>\nWhere does the sound seem to come from?",
        "<audio>\nWhat is the direction of the sound relative to you?"
    ]
    candidate_answers = [
        "The sound comes from the {doa}, and it appears to be the sound of the {audio_keyword}.",
        "It sounds like the {audio_keyword}, coming from the {doa}.",
        "The sound of {audio_keyword} is coming from the {doa} direction."
    ]
    for i, item in tqdm(enumerate(audio_list)):
        for j in range(num_reverb_per_audio):
            new_item = copy.deepcopy(item)
            reverb_item = random.choice(reverb_json)
            spatial_targets = fetch_spatial_targets(reverb_item)
            new_item['id'] = f"14_{i*(j+1)}"
            new_item['conversations']=[
                {
                    "from": "human",
                    "value": random.choice(candidate_questions)
                },
                {
                    "from": "gpt",
                    "value": random.choice(candidate_answers).format(doa=spatial_targets['label'], audio_keyword=item['metadata']['keyword'])
                }
            ]
            new_item['reverb'] = f'SpatialAudio/SpatialSoundQA/mp3d_reverb/binaural/{reverb_item["fname"]}'
            new_item['metadata'].update({'doa': spatial_targets['doa'], 'dis': spatial_targets['dis']})
            new_data.append(new_item)

    with open(f'data/Audio/S2Audio/train.json', 'w') as f:
        json.dump(new_data, f)

def convert_llava_next_200k(json_path, output_path, split, prefix_path="data/"): # id prefix: 10
    raw_data = json.load(open(json_path, 'r'))
    exists_data = [d for d in raw_data if os.path.exists(os.path.join(prefix_path, 'LLaVA-NeXT-Data/llava_next_raw_format/', d['image']))]
    annotations = []
    for data in tqdm(exists_data, desc=split):
        image_file = os.path.join('LLaVA-NeXT-Data/llava_next_raw_format', data['image'])
        annotation = {
            "id": f"10_{data['id']}",
            "conversations": data['conversations'],
            "image": image_file
        }
        annotations.append(annotation)
    
    with open(output_path, 'w') as f:
        json.dump(annotations, f)
    
    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mWavCaps:{len(annotations)}/{len(raw_data)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def convert_m4_instruct(json_path, output_path, split, prefix_path="data/"): # id prefix: 12
    raw_data = json.load(open(json_path, 'r'))
    exists_data = [d for d in tqdm(raw_data) if all([os.path.exists(os.path.join(prefix_path, 'M4-Instruct-Data', img)) for img in d['image']])]
    annotations = []
    for data in tqdm(exists_data, desc=split):
        image_file = [os.path.join('M4-Instruct-Data', img) for img in data['image']]
        data_id = data.get('id', data.get('sample_id', None))
        if data_id is None:
            print(f"Data {data} does not have id or sample_id.")
            continue
        annotation = {
            "id": f"12_{data_id}",
            "conversations": data['conversations'],
            "image": image_file,
            "metadata": {k: v for k, v in data['metadata'].items() if k != 'task_instruction'}
        }
        annotations.append(annotation)
    
    with open(output_path, 'w') as f:
        json.dump(annotations, f)
    
    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mWavCaps:{len(annotations)}/{len(raw_data)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def process_parquet_file(parquet_file, output_dir, json_output_path):
    # Parquet 文件中提取图像数据并保存为 PNG
    def save_image(image_bytes, output_dir, image_id):
        # 将字节流转换为 PIL 图像对象
        image = Image.open(io.BytesIO(image_bytes))
        image_path = os.path.join(output_dir, f"{image_id}.png")
        image.save(image_path, format="PNG")
        return image_path
    
    df = pd.read_parquet(parquet_file, engine='pyarrow')
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 存储每一项的数据
    results = []

    # 遍历每一行数据
    for index, row in tqdm(df.iterrows(), total=len(df), desc=parquet_file):
        image_bytes = row['image']['bytes']  # 获取图像字节流
        image_id = row['id']  # 获取图像 ID
        conversations = row['conversations']  # 获取对话数据

        # 保存图像并获取保存的路径
        image_path = save_image(image_bytes, output_dir, image_id)

        # 构造每一项的字典，并加入到 results 中
        results.append({
            "id": f"11_{image_id}",
            "conversations": list(conversations),
            "image": image_path.split('data/')[-1]
        })

    # 将所有结果保存为 JSON 文件
    with open(json_output_path, 'w') as json_file:
        json.dump(results, json_file, indent=4)

    print(f"JSON output saved to: {json_output_path}")
    print(f"Images saved to: {output_dir}")

# 设置文件路径
def process_parquest_to_png():
    base_dir = 'data/LLaVA-ReCap-118K/data'
    image_save_dir = 'data/LLaVA-ReCap-118K/images'
    os.makedirs(image_save_dir, exist_ok=True)
    parquet_files = [f for f in os.listdir(base_dir) if f.endswith('.parquet')]
    for parquet_file in tqdm(parquet_files):
        parquet_path = os.path.join(base_dir, parquet_file)
        json_save_path = os.path.join(base_dir, f"{parquet_file.split('.')[0]}.json")
        process_parquet_file(parquet_path, image_save_dir, json_save_path)

def convert_llava_recap_118k(json_path, output_path, split, prefix_path="data/"): # id prefix: 11
    # call process_parquest_to_png() to convert parquet files to PNG images and JSON files first
    json_file_list = glob.glob(json_path)
    combined_data = []
    for json_file in json_file_list:
        with open(json_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
            combined_data.extend(data)  # 将当前文件的数据合并到列表中

    # shuffle and save
    np.random.shuffle(combined_data)
    with open(output_path, 'w') as f:
        json.dump(combined_data, f)
    
    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mAudioCaps:{len(combined_data)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def convert_llava_video(json_path, output_path, split, prefix_path="data/"): # id prefix: 13
    json_file_list = glob.glob(json_path)
    combined_data = []
    for json_file in tqdm(json_file_list):
        question_type = split
        if 'mc' in json_file:
            question_type = 'mc_' + question_type
        elif 'oe' in json_file:
            question_type = 'oe_' + question_type

        with open(json_file, 'r', encoding='utf-8') as file:
            data = json.load(file)
        for d in data:
            video_path = os.path.join('LLaVA-Video-178K', d['video'])
            if not os.path.exists(os.path.join(prefix_path, video_path)):
                continue
            d['metadata'] = {
                "question_type": question_type,
                "data_source": d['data_source']
            }
            d['id'] = f"13_{d['id']}"
            d['video'] = video_path
            del d['data_source']
        combined_data.extend(data)  # 将当前文件的数据合并到列表中

    # shuffle and save
    np.random.shuffle(combined_data)
    with open(output_path, 'w') as f:
        json.dump(combined_data, f)
    
    file_size = os.path.getsize(output_path) / 10e6 # MB

    print(f"\033[1;32mAudioCaps:{len(combined_data)} annotations save to [{output_path}]({file_size:.2f} MB)\033[0m")

def combine_s2_and_train():
    s2_data = json.load(open('data/Audio/train_s2.json', 'r'))
    train_data = json.load(open('data/Audio/train.json', 'r'))
    id_times = {i:0 for i in set([d['id'] for d in s2_data])}
    all_data = []
    for d in tqdm(train_data):
        if d['id'] in id_times:
            d['id'] = f"{d['id']}_0"
            all_data.append(d)
    for d in tqdm(s2_data):
        id_times[d['id']] += 1
        d['id'] = f"{d['id']}_{id_times[d['id']]}"
        all_data.append(d)
    with open('data/Audio/train_all.json', 'w') as f:
        json.dump(all_data, f)

def tmp():
    # convert_spatialsoundqa('data/Audio/SpatialAudio/SpatialSoundQA/closed-end/stage1-clsdoa/eval-stage1-doa.json', 'data/Audio/SpatialAudio/SpatialSoundQA/eval_stage1_2.json', 'stage1_eval')
    # construct_s2_audio_dataset('val')
    # filter_too_large_file('data/Audio/train_s2.json', 50)
    # convert_anno_format('llava-next')
    # convert_anno_format('llava-recap-118k')
    # convert_anno_format('llava-video', 'caption')
    # process_parquest_to_png()

    # filter_too_large_file('data/LLaVA-Video-178K/all_qa.json', [0, 100], 'video', 'data/')
    # construct_freesound_audio_dataset(60)
    # convert_anno_format('spatialsoundqa', 'stage3_train')
    combine_s2_and_train()

if __name__ == "__main__":
    tmp()
    # combine_json(["data/Audio/AudioCaps/val.json", "data/Audio/clotho/clotho_captions_evaluation.json"], "data/Audio/eval_audiocaps_clotho.json")
    # convert_anno_format("audiocaps", "train")
    # convert_anno_format("clotho", "development")

    # convert_anno_format("wavcaps", "AudioSet_SL_flac")
    # convert_anno_format("wavcaps", "FreeSound_flac")
    # convert_anno_format("spatialsoundqa", "stage1_train")

    # json_file_list = ['data/Audio/WavCaps/AudioSet_SL_flac.json', 'data/Audio/WavCaps/BBC_Sound_Effects_flac.json', 'data/Audio/WavCaps/FreeSound_flac.json', 'data/Audio/WavCaps/SoundBible_flac.json']
    # combine_json(json_file_list, "data/Audio/WavCaps/wavcaps.json")

    # json_file_list = ['data/Audio/train_audiocaps_clotho.json', 'data/Audio/WavCaps/wavcaps.json']
    # combine_json(json_file_list, "data/Audio/all.json")

    # split_json("data/Audio/all.json", ["data/Audio/train.json", "data/Audio/val.json", "data/Audio/test.json"], split_ratio=[0.9, 0.05, 0.05])
    # filter_too_large_file("data/Audio/SpatialAudio/SpatialSoundQA/train_stage2.json", threshold=100)

    # data_dir = "./train"
    # vis_dir = "./vis"

    # if not os.path.exists(vis_dir):
    #     os.makedirs(vis_dir)

    # json_path_list = sorted(glob.glob(data_dir + "/*.json"))
    # for json_path in json_path_list:
    #     img_path = json_path.replace(".json", ".jpg")
    #     img = cv2.imread(img_path)[:, :, ::-1]

    #     # In generated mask, value 1 denotes valid target region, and value 255 stands for region ignored during evaluaiton.
    #     mask, comments, is_sentence = get_mask_from_json(json_path, img)

    #     ## visualization. Green for target, and red for ignore.
    #     valid_mask = (mask == 1).astype(np.float32)[:, :, None]
    #     ignore_mask = (mask == 255).astype(np.float32)[:, :, None]
    #     vis_img = img * (1 - valid_mask) * (1 - ignore_mask) + (
    #         (np.array([0, 255, 0]) * 0.6 + img * 0.4) * valid_mask
    #         + (np.array([255, 0, 0]) * 0.6 + img * 0.4) * ignore_mask
    #     )
    #     vis_img = np.concatenate([img, vis_img], 1)
    #     vis_path = os.path.join(
    #         vis_dir, json_path.split("/")[-1].replace(".json", ".jpg")
    #     )
    #     cv2.imwrite(vis_path, vis_img[:, :, ::-1])
    #     print("Visualization has been saved to: ", vis_path)
