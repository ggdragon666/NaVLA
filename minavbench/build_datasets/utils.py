import cv2
import gzip
import json
import os
import textwrap
import math
import random
import numpy as np
import moviepy.editor as mpy
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Union
from moviepy.audio.AudioClip import CompositeAudioClip, AudioArrayClip
from omegaconf import OmegaConf
from scipy.signal import fftconvolve
from tqdm import tqdm
from PIL import Image
# from habitat_sim.utils.common import d3_40_colors_rgb
import glob

action2id = {
    "stop": 0,
    "move_forward": 1,
    "turn_left": 2,
    "turn_right": 3,
    "look_up": 4,
    "look_down": 5
}

id2action = {v: k for k, v in action2id.items()}

# json读取函数
def read_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

# json写入函数
def write_json(file_path, data):
    def convert_ndarray_to_list_in_dict(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert_ndarray_to_list_in_dict(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert_ndarray_to_list_in_dict(i) for i in obj]
        return obj
    data = convert_ndarray_to_list_in_dict(data)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)

def combine_json(file_list, keys_list, output_path):
    data = {}
    for file_path, keys in tqdm(zip(file_list, keys_list), desc="Combining json files"):
        with open(file_path, 'r') as f:
            tmp_data = json.load(f)
        for key in keys:
            data[key] = tmp_data[key]
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)

# json.gz读取函数
def read_json_gz(file_path):
    with gzip.open(file_path, 'r') as f:
        data = json.load(f)
    return data

def read_image(file_path):
    """ return image in RGB order, numpy array type"""
    img = cv2.imread(file_path)[:,:,::-1]
    # img = np.array(Image.open(file_path))
    return img

def write_image(file_path, img: Union[Image.Image, np.ndarray]):
    """ img can be either `numpy array`(rgb order) or `PIL.Image`"""
    if isinstance(img, Image.Image):
        img.save(file_path)
    elif isinstance(img, np.ndarray):
        cv2.imwrite(file_path, img[:, :, ::-1])

def dump_config(file_path, cfg):
    OmegaConf.save(cfg, file_path)

def save_candidate_viewpoint_obs(
    obs: List[Dict[str, np.ndarray]],
    infos: List[Dict[str, float]], ## 保存到图片名的信息
    target_obj_ids: List[int],
    save_dir: str,
    save_cropped: bool = False,
    size: Tuple[int, int] = (512, 512),
) -> None:
    """Write coverage stats on candidate images and save all to disk"""
    os.makedirs(save_dir, exist_ok=True)

    font = cv2.FONT_HERSHEY_SIMPLEX
    loc = (50, 50)
    lt = cv2.LINE_AA
    w = (255, 255, 255)
    b = (0, 0, 0)

    for i, (o, info, oid) in enumerate(zip(obs, infos, target_obj_ids)):
        # txt = f"Frame coverage: {round(info['fc'], 2)}"
        info_txt = '_'.join([f'{k}{v:.3f}' for k, v in info.items()])
        rgb_img = o["rgb"][:,:,:3]
        if save_cropped:
            img = np.concatenate(
                (
                    resize_image(rgb_img, size), 
                    resize_image(crop_object_using_bbox(rgb_img, o["semantic"], oid, False), size), 
                    resize_image(extract_object_mask(o["semantic"], oid), size)
                ), 
                axis=1
            )
        else:
            img = np.concatenate(
                (
                    resize_image(rgb_img, size), 
                    resize_image(extract_object_mask(o["semantic"], oid), size)
                ), 
                axis=1
            )
        # img = cv2.putText(img, txt, loc, font, 1, b, 4, lt)
        # img = cv2.putText(img, txt, loc, font, 1, w, 2, lt)
        # cv2.imwrite(os.path.join(save_dir, f"{i}_{info_txt}.png"), img)
        write_image(os.path.join(save_dir, f"{i}_{info_txt}.png"), img)

# fftconvolve(waveform, binaural_rir.T, mode='full') 等价于impulse_response_to_sound(binaural_rir, waveform[0])
def impulse_response_to_sound(binaural_rir, source_sound):
    '''
        binaural_rir: (num_sample, num_channel)
        source_sound: mono sound, (num_sample)
    '''
    binaural_convolved = np.array([fftconvolve(source_sound, binaural_rir[:, channel]) for channel in range(binaural_rir.shape[-1])])
    return binaural_convolved

def get_floor_height(sim, search_center: np.ndarray) -> float:
    """Floor height estimation: snap the bbox centroid to the navmesh"""
    point = np.asarray(search_center)[:, None]
    snapped = sim.pathfinder.snap_point(point)

    # the centroid should not be lower than the floor
    tries = 0
    while point[1, 0] < snapped[1]:
        point[1, 0] -= 0.05
        snapped = sim.pathfinder.snap_point(point)
        tries += 1
        if tries > 40:  # trace 2.0m down.
            break

    return snapped[1]

# def convert_semantic_object_to_mp3d_rgb(semantic_obs):
#     semantic_img = Image.new("P", (semantic_obs.shape[1], semantic_obs.shape[0]))
#     semantic_img.putpalette(d3_40_colors_rgb.flatten())
#     semantic_img.putdata((semantic_obs.flatten() % 40).astype(np.uint8))
#     semantic_img = semantic_img.convert("RGB")
#     return np.array(semantic_img)

def convert_semantic_object_to_hm3d_rgb(semantic_obs, id2obj):
    height, width, _ = semantic_obs.shape
    rgb_data = np.zeros((height, width, 3), dtype=np.uint8)
    obj_ids = semantic_obs[:, :, 0]
    unique_obj_ids = np.unique(obj_ids)  # each object instance id
    for obj_id in unique_obj_ids:
        if obj_id in id2obj:
            mask = obj_ids == obj_id
            rgb_data[mask] = id2obj[obj_id]['color']
    # print("Time: {}, {}".format(time_1, time_2))
    return rgb_data

def resize_frames(frames, max_resolution=1000):
    # 找到最大尺寸
    max_height = max(frame.shape[0] for frame in frames)
    max_width = max(frame.shape[1] for frame in frames)
    
    # 如果分辨率超过 1000，等比缩放为原来的 1/2
    if max_width > max_resolution or max_height > max_resolution:
        max_width = max_width // 2
        max_height = max_height // 2
        frames = [cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2)) for frame in frames]
    
    # 调整所有帧为最大尺寸（pad）
    resized_frames = []
    for frame in frames:
        pad_height = max_height - frame.shape[0]
        pad_width = max_width - frame.shape[1]
        padded_frame = cv2.copyMakeBorder(frame, 
            pad_height // 2, pad_height - pad_height // 2,  # 上下填充
            pad_width // 2, pad_width - pad_width // 2,     # 左右填充
            cv2.BORDER_CONSTANT, value=(0, 0, 0)            # 黑色填充
        )
        resized_frames.append(padded_frame)
    
    return resized_frames

def images_to_video(images, output_path, fps=30):
    frames = resize_frames(images)
    height, width, _ = frames[0].shape
    
    # 初始化视频写入器（mp4v: mp4 编码格式）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 设置压缩率（通过 OpenCV 的 VideoWriter 属性）
    # out.set(cv2.VIDEOWRITER_PROP_QUALITY, 100 - crf)  # 将 crf 映射到 0-100 的质量范围
    
    # 写入帧
    for frame in frames:
        out.write(frame)
    
    # 释放视频写入器
    out.release()


def images_to_video_with_audio(
    images: List[np.ndarray],
    output_dir: str,
    video_name: str,
    audios: List[str],
    sr: int,
    fps: int = 10,
    quality: Optional[float] = 5,
    **kwargs
):
    r"""Calls imageio to run FFMPEG on a list of images. For more info on
    parameters, see https://imageio.readthedocs.io/en/stable/format_ffmpeg.html
    Args:
        images: The list of images. Images should be HxWx3 in RGB order.
        output_dir: The folder to put the video in.
        video_name: The name for the video.
        audios: raw audio files
        fps: Frames per second for the video. Not all values work with FFMPEG,
            use at your own risk.
        quality: Default is 5. Uses variable bit rate. Highest quality is 10,
            lowest is 0.  Set to None to prevent variable bitrate flags to
            FFMPEG so you can manually specify them using output_params
            instead. Specifying a fixed bitrate using ‘bitrate’ disables
            this parameter.
    """
    assert 0 <= quality <= 10
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    images = resize_frames(images)
    video_name = video_name.replace(" ", "_").replace("\n", "_") + ".mp4"
    video_clip = mpy.ImageSequenceClip(images, fps=fps)

    audio_clips = []
    multiplier = 1
    for i, audio in enumerate(audios):
        start_idx = int(sr * 1 / fps * i) % len(audio.T) ## 因为audio是conv（RIR，完整原始音频）得到的，所以要截取片段。TODO: 在conv的时候就截取好
        end_idx = min(start_idx + int(sr * 1 / fps), len(audio.T))
        audio_clip = AudioArrayClip(audio.T[start_idx: end_idx] * multiplier, fps=sr)
        audio_clip = audio_clip.set_start(1 / fps * i) ## 设置clip在整个视频中的开始时间
        audio_clips.append(audio_clip)
    if len(audio_clips) != 0:
        composite_audio_clip = CompositeAudioClip(audio_clips)
        video_with_new_audio = video_clip.set_audio(composite_audio_clip)
        video_with_new_audio.write_videofile(os.path.join(output_dir, video_name))
    else:
        video_clip.write_videofile(os.path.join(output_dir, video_name))

def statistics_categories(split):
    file_paths = glob.glob(f'data/datasets/goat_bench/v1/{split}/content/*.json.gz')
    scene_data = {}
    for file_path in tqdm(file_paths, desc="Reading files"):
        data = read_json_gz(file_path)["goals"]
        scene_data.update(data)

    # 判断scene_data["goals"]字典的每个值
    instance_num = 0
    categories_set = set()
    not_matched_categories = set()
    category_mapping = defaultdict(set)
    for k, supergoals in tqdm(scene_data.items(), desc="Checking categories"):
        for goal in supergoals:
            hm3d_category = goal["object_id"].split("_")[0]
            instance_num += 1
            categories_set.add(goal["object_category"])
            category_mapping[hm3d_category].add(goal["object_category"])
            if goal["object_category"] != hm3d_category:
                not_matched_categories.add((goal["object_category"], hm3d_category))
    print('=' * 40 + f" {split} split " + '=' * 40)
    print(f"Nonmatched categories in {split} split:", not_matched_categories)
    print(f"# Nonmatched categories in {split} split:", len(not_matched_categories))
    print(f"# Categories in {split} split:", len(categories_set))
    print(f"# Instances in {split} split:", instance_num)
    return not_matched_categories, categories_set, category_mapping

def crop_object_using_bbox(rgb_img, semantic_img, semantic_id, keep_ratio=True):
    semantic_img = semantic_img[:, :, 0] if semantic_img.ndim == 3 else semantic_img
    object_points = np.argwhere(semantic_img == semantic_id)
    y_min, x_min = object_points.min(axis=0)
    y_max, x_max = object_points.max(axis=0) + 1

    if keep_ratio:
        h = y_max - y_min
        w = x_max - x_min
        if h > w:
            diff = h - w
            x_min = max(0, x_min - diff // 2)
            x_max = min(rgb_img.shape[1], x_max + diff // 2)
        elif w > h:
            diff = w - h
            y_min = max(0, y_min - diff // 2)
            y_max = min(rgb_img.shape[0], y_max + diff // 2)
    return rgb_img[y_min: y_max, x_min: x_max]

def crop_object_using_mask(rgb_img, semantic_img, semantic_id):
    semantic_img = semantic_img[:, :, 0] if semantic_img.ndim == 3 else semantic_img
    mask = np.where(semantic_img == semantic_id, 1, 0)
    mask = mask[:, :, None].repeat(3, axis=2)  # (h, w) → (h, w, 3)
    return rgb_img * mask

def resize_image(image, size):
    if isinstance(image, np.ndarray): ## must be RGB order
        image = Image.fromarray(image)
    return image.resize(size, Image.LANCZOS)

def extract_object_mask(semantic_img, oid):
    """ 把非目标物体id的像素都mask掉/变成黑的，目标物体像素变成白的 """
    if semantic_img.ndim == 3:
        semantic_img = semantic_img[:, :, 0]
    mask_img = (np.where(semantic_img == oid, 1, 0) * 255.0)
    mask_img = mask_img[:, :, None].repeat(3, axis=2)
    return mask_img.astype(np.uint8)

def append_text_to_image(image: np.ndarray, text: Union[str, list], font_size=0.5):
    h, w, c = image.shape
    font_thickness = 1
    font = cv2.FONT_HERSHEY_SIMPLEX
    blank_image = np.zeros(image.shape, dtype=np.uint8)

    char_size = cv2.getTextSize(" ", font, font_size, font_thickness)[0]
    lines = []
    text = text if isinstance(text, list) else [text]
    for t in text:
        lines.extend(textwrap.wrap(t, width=int(w / char_size[0])))
        lines.append("")
                     
    y = 0
    for line in lines:
        textsize = cv2.getTextSize(line, font, font_size, font_thickness)[0]
        if line == "":
            y += 5
            continue
        y += textsize[1] + 10
        x = 10
        cv2.putText(
            blank_image,
            line,
            (x, y),
            font,
            font_size,
            (255, 255, 255),
            font_thickness,
            lineType=cv2.LINE_AA,
        )
    text_image = blank_image[0: y + 10, 0: w]
    final = np.concatenate((image, text_image), axis=0)
    return final

def fetch_spatial_targets(reverb_item):
    # 它的agent朝向应该和世界坐标一致，所以不需要考虑agent rotation
    sensor_position = np.array([float(i) for i in reverb_item['sensor_position'].split(',')])
    source_position = np.array([float(i) for i in reverb_item['source_position'].split(',')])
    distance = np.linalg.norm(sensor_position - source_position)
    distance = round(distance * 2) # 21 classes
    
    # NOTE: pay attention to the coordinate system
    dx = source_position[0] - sensor_position[0] # LEFT-RIGHT
    dy = source_position[1] - sensor_position[1] # UP-DOWN
    dz = source_position[2] - sensor_position[2] # FRONT-BACK

    azimuth_degrees = math.degrees(math.atan2(-dz, dx)) # degree
    azimuth_degrees = (round(azimuth_degrees) + 360) % 360 # [-180, -0] -- > [+180, +360]; [0, 180] --> [0, +180]
    elevation_degrees = math.degrees(math.atan(dy / math.sqrt(dx**2 + dz**2))) # degree
    elevation_degrees = (round(elevation_degrees) + 90) % 180 # [-90, 90] --> [0, 179], need reverse

    spaital_targets = { 
        "distance": distance,         
        "azimuth": azimuth_degrees,     # 0: 右， 90：前， 180：左， 270：后
        "elevation": elevation_degrees, # 0: 下,  90：水平， 180：上
        "dx_dy_dz": [f'{dx:.2f}', f'{dy:.2f}', f'{dz:.2f}']
    }   
    return spaital_targets

def get_bina_audio(audio_json, reverb_json, num):
    import sys
    import soundfile as sf
    sys.path.append('../../model/NaVLA')
    from llava.utils import process_audio
    audio_json = json.load(open(audio_json, 'r'))
    reverb_json = json.load(open(reverb_json, 'r'))['data']
    items = dict()
    for i in tqdm(range(num)):
        audio_item = audio_json[i]
        reverb_item = random.choice(reverb_json)
        # load
        audio_file = os.path.join('data/Audio/SpatialAudio/SpatialSoundQA/AudioSet', audio_item['folder'], audio_item['id']+'.wav')
        reverb_file = os.path.join('data/Audio/SpatialAudio/SpatialSoundQA/mp3d_reverb', 'binaural', reverb_item['fname'])
        audio, sr = process_audio(audio_file, reverb_file)
        spatial_label = fetch_spatial_targets(reverb_item)
        # save
        audio_save_path = f'tmp/audios/{i}.wav'
        audio = audio.permute(1, 0).cpu().numpy() # (32000, 2)
        sf.write(audio_save_path, audio, sr)
        items[i] = {
            "audio_file": audio_file,
            "reverb_file": reverb_file,
            "spaial_label": spatial_label
        }
    json.dump(items, open('tmp/audios/bina_audio.json', 'w'))

def test_audio():

    audio_json = 'data/Audio/SpatialAudio/SpatialSoundQA/AudioSet/metadata/eval.json'
    reverb_json = 'data/Audio/SpatialAudio/SpatialSoundQA/mp3d_reverb/eval_reverberation.json'
    num = 20
    get_bina_audio(audio_json, reverb_json, num)

if __name__ == "__main__":
    img = np.array(Image.open("tmp/minavbench/image_goals/HkseAnWCgqk_lang/cabinet_129_9_fc0.230_s0.038_cs0.258.png"))
    img = append_text_to_image(img, "Candidate audios: [door sliding: 50%, clinking (dishes): 30%, creaking (if old): 20%]")
    write_image('tmp/a.png', img)
    fawegf

    # # 读取data/datasets/goat_bench/v1/val_seen/content目录下的所有.json.gz文件
    # splits = ['train', 'val_seen', 'val_seen_synonyms', 'val_unseen']
    # not_matched_categories = set()
    # categories_set = set()
    # category_mapping = dict()
    # for split in splits:
    #     nmc_split, cs_split, cm_split = statistics_categories(split)
    #     not_matched_categories.update(nmc_split)
    #     categories_set.update(cs_split)
    #     category_mapping.update(cm_split)
    # category_mapping = {k: list(v)[0] for k, v in category_mapping}
    # print('=' * 40)
    # print(f"all unmatched categories:", not_matched_categories)
    # print(f"Total number of not matched categories:", len(not_matched_categories))
    # print(f"Total number of unique categories:", len(categories_set))
    # write_json("tmp/goat_category_mapping.json", category_mapping)

    image_file = 'tmp/viewpoint/4ok3usBNeis_filtered/freezer_2/18_fc0.151533203125.png'
    image = cv2.imread(image_file)[:, :, ::-1]
    # image = np.array(Image.open(image_file))
    # 把图片均分成左右两部分
    rgb_image = image[:, :image.shape[1] // 2]
    semantic_image = image[:, image.shape[1] // 2:]
    write_image("tmp/rgb.png", rgb_image)
    cropped_image = crop_object_using_bbox(rgb_image, semantic_image, 254)
    write_image("tmp/cropped_image_1.png", cropped_image)
    cropped_image = crop_object_using_mask(rgb_image, semantic_image, 254)
    write_image("tmp/cropped_image.png", cropped_image)
    print('aaa')
