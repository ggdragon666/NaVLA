import argparse
import torch
import json
import os
import math
import cv2
import base64
import time
import copy
import numpy as np

from llava import conversation as conversation_lib
from llava.constants import IGNORE_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IMAGE_TOKEN_INDEX
from llava.constants import DEFAULT_AUDIO_TOKEN, AUDIO_TOKEN_INDEX, DEFAULT_AUD_START_TOKEN, DEFAULT_AUD_END_TOKEN, SPECIAL_TOKENS
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import convert_data_dtype_device
from llava.utils import process_video_with_decord, process_audio, process_video_frames
from llava.mm_utils import process_anyres_image, tokenizer_multimodal_token, get_model_name_from_path, process_image, estimate_tokens_and_resample_video, pad_sequence, KeywordsStoppingCriteria
from llava.text_utils import *
from llava.model.language_model.navla import NaVLAForCausalLM
from tqdm import tqdm
from decord import VideoReader, cpu
from transformers import AutoConfig
from PIL import Image

def parse_args():
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser()

    ## TODO: 用一个文件表示data，代替video_path、audio_path、reverb_path、prompt
    parser.add_argument("--device", default="cuda:0", required=False)
    parser.add_argument("--image_folder", help="Path to the image files.", required=False)
    parser.add_argument("--video_folder", help="Path to the video files.", required=False)
    parser.add_argument("--audio_folder", help="Path to the audio files.", required=False)
    parser.add_argument("--reverb_folder", help="Path to the reverb files.", default=None, required=False)
    parser.add_argument("--input_file", help="Path to the input JSON file.", required=True)
    parser.add_argument("--output_dir", help="Directory to save the model results JSON.", required=True)
    parser.add_argument("--output_name", help="Name of the file for storing results JSON.", required=True)
    parser.add_argument("--model_path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--conv_mode", type=str, default="plain")
    parser.add_argument("--mm_resampler_type", type=str, default=None)
    parser.add_argument("--mm_spatial_pool_stride", type=int, default=2)
    parser.add_argument("--mm_spatial_pool_out_channels", type=int, default=1024)
    parser.add_argument("--mm_spatial_pool_mode", type=str, default="bilinear")
    parser.add_argument("--mm_newline_position", type=str, default="grid")
    parser.add_argument("--image_aspect_ratio", type=str, default="anyres_max_9")
    parser.add_argument("--image_grid_pinpoints", type=str, default="[(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)]")
    parser.add_argument("--mm_patch_merge_type", type=str, default="spatial_unpad")
    parser.add_argument("--overwrite", type=lambda x: (str(x).lower() == 'true'), default=True)
    parser.add_argument("--for_get_frames_num", type=int, default=4)
    parser.add_argument("--load_8bit",  type=lambda x: (str(x).lower() == 'true'), default=False)
    parser.add_argument("--prompt", type=str, default=None) 
    parser.add_argument("--api_key", type=str, help="OpenAI API key")

    parser.add_argument("--video_fps", type=int, default=1)
    parser.add_argument("--frames_upbound", type=int, default=50)
    parser.add_argument("--add_time_instruction", type=str, default=False)
    parser.add_argument("--force_sample", type=lambda x: (str(x).lower() == 'true'), default=False)
    parser.add_argument("--rope_scaling_factor", type=int, default=1)

    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()

class DataArgs:
    def __init__(self, image_folder, video_folder, audio_folder, reverb_folder, tokenizer, image_processor, **kwargs):
        self.image_folder = image_folder
        self.video_folder = video_folder
        self.audio_folder = audio_folder
        self.reverb_folder = reverb_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        # self.image_aspect_ratio = kwargs.get("image_aspect_ratio", "anyres_max_9")
        self.image_aspect_ratio = kwargs.get("image_aspect_ratio", "pad")
        self.image_grid_pinpoints = kwargs.get("image_grid_pinpoints", "[(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)]")
        self.mm_use_im_start_end = kwargs.get("mm_use_im_start_end", False)
        self.mm_use_aud_start_end = kwargs.get("mm_use_aud_start_end", False)

        self.video_fps = kwargs.get("video_fps", 1)
        self.frames_upbound = kwargs.get("frames_upbound", 50)
        self.add_time_instruction = kwargs.get("add_time_instruction", False)
        self.force_sample = kwargs.get("force_sample", False)
        self.is_multimodal = kwargs.get("is_multimodal", True)
        self.is_vla = kwargs.get("is_vla", True)
    

def preprocess_prompt_to_input(list_data_dict, i, data_args):
    tokenizer = data_args.tokenizer
    sources = list_data_dict[i]
    if isinstance(i, int):
        sources = [sources]
    start_time = time.time()
    image, video, audio = None, None, None
    if "image" in sources[0]: ## 单图 + 多图 预处理
        key = "image"
        image_file = list_data_dict[i]["image"]
        if type(image_file) is list:  ## 单图预处理，根据不同策略
            image = [process_image(f, data_args=data_args) for f in image_file]
            if len(image_file) > 1:   ## 多图预处理，统一用pad
                image = [process_image(f, "pad", data_args=data_args) for f in image_file]
                image = [[im[0], im[1], "image"] for im in image]
        else:
            image = [process_image(image_file, data_args=data_args)]
    if "video" in sources[0]:
        key = "video"
        video_file = list_data_dict[i]["video"]
        video_folder = data_args.video_folder
        if isinstance(video_file, list): ## 帧序列形式： frame1.png, frame2, frame3, ...
            try:
                frame_list = video_file
                if isinstance(video_file[0], str):
                    frame_list = [os.path.join(video_folder, frame_file) for frame_file in frame_list]
                video, video_size, num_frames = process_video_frames(frame_list, data_args)
                processor = data_args.image_processor                
                video = processor.preprocess(video, return_tensors="pt")["pixel_values"] 
                video = [(video, video_size, "video")]
            except Exception as e:
                print(f"Error: {e}")
                print(f"Failed to read video file: {video_file}")
        else: ## 视频形式：video.mp4
            video_file = os.path.join(video_folder, video_file)
            suffix = video_file.split(".")[-1]
            if not os.path.exists(video_file):
                print("File {} not exist!".format(video_file))

            try:
                video, video_time, frame_time, num_frames_to_sample = process_video_with_decord(video_file, data_args)

                processor = data_args.image_processor
                video = processor.preprocess(video, return_tensors="pt")["pixel_values"] ## [#frames, H, W, 3] → [#frames, 3, 336, 336]
                if data_args.add_time_instruction:
                    time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {num_frames_to_sample} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
                    sources[0]["conversations"][0]["value"] = f'{DEFAULT_IMAGE_TOKEN}\n{time_instruciton}\n{sources[0]["conversations"][0]["value"].replace(DEFAULT_IMAGE_TOKEN, "")}'
                video = [(video, video[0].size, "video")]
            except Exception as e:
                print(f"Error: {e}")
                print(f"Failed to read video file: {video_file}")
    if "audio" in sources[0]:
        key = "audio"
        # 单声源：立体声音频：audio； 单声道音频：audio； 单声道音频+混响：audio, reverb
        # 双声源：立体声音频：audio, audio2； 单声道音频+混响：audio, reverb, audio2, reverb2
        audio_folder = getattr(data_args, "audio_folder", "")
        reverb_folder = getattr(data_args, "reverb_folder", audio_folder)
        audio_file = list_data_dict[i]["audio"]
        reverb_file = list_data_dict[i].get("reverb", None) ## TODO: check
        audio_file2 = list_data_dict[i].get("audio2", None)
        reverb_file2 = list_data_dict[i].get("reverb2", None)
        if isinstance(audio_file, str):
            audio_file = os.path.join(audio_folder, audio_file)
            if reverb_file is not None:
                reverb_file = os.path.join(reverb_folder, reverb_file)
            if audio_file2 is not None:
                audio_file2 = os.path.join(audio_folder, audio_file2)
            if reverb_file2 is not None:
                reverb_file2 = os.path.join(reverb_folder, reverb_file2)
            if not os.path.exists(audio_file):
                print("File {} not exist!".format(audio_file))
        try:
            audio, audio_sr = process_audio(audio_file, reverb_file, audio_file2, reverb_file2) ## TODO: check
            audio = [(audio, audio_sr, "audio")]
        except Exception as e:
            print(f"Error: {e}")
            print(f"Failed to read audio file: {audio_file}")
            raise e
    if "action" in sources[0]:
        key = "action"
        action = list_data_dict[i]["action"]
        action = torch.tensor(action, dtype=torch.float32)
    
    ## 预处理对话
    is_multi_modal = any(modality in sources[0] for modality in ["image", "video", "audio"])
    sources = copy.deepcopy([e["conversations"] for e in sources])

    ## 按照LLM conversation模板预处理，并tokenize
    has_image = ("image" in list_data_dict[i]) or ("video" in list_data_dict[i])
    has_audio = "audio" in list_data_dict[i]
    data_dict = preprocess(sources, tokenizer, has_image=has_image, has_audio=has_audio)

    ## 超过上下文窗口，重采样视频。 TODO: now is hard code, change to variable
    input_ids = data_dict["input_ids"][0]
    tokens_num = estimate_tokens_and_resample_video(input_ids, image, video, audio, tokenizer)

    ## 构建返回dict
    data_dict = dict(
        input_ids = data_dict["input_ids"][0], 
        labels = data_dict["labels"][0],
        prompt = data_dict.get("prompt", None),
        id = list_data_dict[i].get("id", i),
        source = list_data_dict[i],
        tokens_num = tokens_num
    )
    if "image" in list_data_dict[i]:
        data_dict["image"] = image
    elif data_args.is_multimodal: ## add a dummy image/video/audio
        crop_size = data_args.image_processor.crop_size
        data_dict["image"] = [
            (torch.zeros(1, 3, crop_size["height"], crop_size["width"]), (crop_size["width"], crop_size["height"]), "text"),
        ]
    if "video" in list_data_dict[i]:
        data_dict["video"] = video ## TODO: 改成"video"?
    elif data_args.is_multimodal: ## add a dummy image/video/audio
        crop_size = data_args.image_processor.crop_size
        data_dict["video"] = [
            (torch.zeros(1, 3, crop_size["height"], crop_size["width"]), (crop_size["width"], crop_size["height"]), "text"),
        ]
    if "audio" in list_data_dict[i]:
        data_dict["audio"] = audio
    elif data_args.is_multimodal: ## add a dummy image/video/audio
        data_dict["audio"] = [((torch.zeros(1, 44100*7), torch.zeros(2, 32000*10)), (44100, 32000), "text")]  ## 32000 * 10s
    if "action" in list_data_dict[i]:
        data_dict["action"] = action
        
    end_time = time.time()
    # print(f"Taking {end_time - start_time:.2f}s to process sample {i}: {data_dict['id']}")
    return data_dict
    
def preprocess_input_to_batch(instances, tokenizer):
    # from DataCollator.__call__
    input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
    input_ids = [_input_ids[: tokenizer.model_max_length] for _input_ids in input_ids]
    labels = [_labels[: tokenizer.model_max_length] for _labels in labels]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0 # This gets the best result. Don't know why.
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id, tokenizer=tokenizer)
    labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX, tokenizer=tokenizer)
    batch = dict(input_ids=input_ids, labels=labels.long() if labels.dtype == torch.int32 else labels, attention_mask=input_ids.ne(tokenizer.pad_token_id))

    images, image_sizes = [], []
    videos, video_sizes = [], []
    audios, audio_srs = [], []
    modalities = []
    for instance in instances:
        modality = []
        if "image" in instance:
            im_list = instance["image"]
            for im in im_list:
                images.append(im[0])
                image_sizes.append(im[1])
                modality.append(im[2])
        if "video" in instance:
            video_list = instance["video"]
            for video in video_list:
                videos.append(video[0])
                video_sizes.append(video[1])
                modality.append(video[2])
        if "audio" in instance:
            audios.append(instance["audio"][0][0])
            audio_srs.append(instance["audio"][0][1])
            if isinstance(modality[0], list):
                for m in modality:
                    m.append(instance["audio"][0][2])
            else:
                modality.append(instance["audio"][0][2])
        if "action" in instance:
            batch["actions"] = [instance["action"] for instance in instances]
        if "prompt" in instance:
            batch["prompts"] = [instance["prompt"] for instance in instances]

        if isinstance(modality[0], list):
            for m in modality:
                modalities.append(tuple(set(m)))
        else:
            modalities.append(tuple(set(modality)))

    if len(images) > 0:
        batch["images"] = images
    
    if len(image_sizes) > 0:
        batch["image_sizes"] = image_sizes

    if len(videos) > 0:
        batch["videos"] = videos

    if len(video_sizes) > 0:
        batch["video_sizes"] = video_sizes

    if len(audios) > 0:
        batch["audios"] = audios
    
    if len(audio_srs) > 0:
        batch["audio_srs"] = audio_srs
    
    if len(modalities) > 0:
        batch["modalities"] = modalities

    batch["sources"] = [instance["source"] for instance in instances] ## for debug
    batch["tokens_num"] = [instance["tokens_num"] for instance in instances]

    conv = conversation_lib.default_conversation.copy()
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    # batch["stopping_criteria"] = [KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)]
    return batch
    

def preprocess_video(video_path, image_processor, args):
    video, video_time, frame_time, num_frames_to_sample = process_video_with_decord(video_path, args)
    time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {len(video[0])} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
    video_size = video[0].size
    video = image_processor.preprocess(video, return_tensors="pt")["pixel_values"]
    return (video, video_size, "video"), time_instruciton

def preprocess_audio(audio_path, reverb_path=None, audio_path2=None, reverb_path2=None, args=None):
    audio, audio_sr = process_audio(audio_path, reverb_path, audio_path2, reverb_path2, args)
    return (audio, audio_sr, "audio")

def preprocess_prompt(prompt, model, tokenizer, video=None, audio=None, time_instruction=None,  args=None):
    ## TODO: call preprocess_multimodal() + preprocess()
    if audio is not None and DEFAULT_AUDIO_TOKEN not in prompt:
        prompt = DEFAULT_AUDIO_TOKEN + "\n" + prompt
    if video is not None and DEFAULT_IMAGE_TOKEN not in prompt:
        prompt = DEFAULT_IMAGE_TOKEN + "\n" + prompt
    if model.config.mm_use_im_start_end:
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)
    if video is not None and args.add_time_instruction:
        prompt = time_instruction + "\n" + prompt

    conv = conv_templates[args.conv_mode].copy()
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_multimodal_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()
    attention_mask=input_ids.ne(tokenizer.pad_token_id).long()
    # labels = copy.deepcopy(input_ids)
    # tokenized_len = len(tokenizer_multimodal_token(conv[0]["value"], tokenizer))
    # labels[:tokenized_len] = IGNORE_INDEX

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
    return prompt, input_ids, attention_mask, stopping_criteria

def run_inference(args):
    """
    Run inference on ActivityNet QA DataSet using the Video-ChatGPT model.

    Args:
        args: Command-line arguments.
    """
    ## 初始化模型
    if True:
        model_name = get_model_name_from_path(args.model_path)
        # Overwrite the config if needed
        overwrite_config = None
        if args.overwrite == True:
            cfg_pretrained = AutoConfig.from_pretrained(args.model_path)
            overwrite_config = {}
            overwrite_config["mm_spatial_pool_mode"] = args.mm_spatial_pool_mode
            overwrite_config["mm_spatial_pool_stride"] = args.mm_spatial_pool_stride
            overwrite_config["mm_newline_position"] = args.mm_newline_position

            least_token_number = args.for_get_frames_num*(24//args.mm_spatial_pool_stride)**2 + 1000 ## 24=336/14；每frame需要12*12个token
            scaling_factor = max(math.ceil(least_token_number/4096), args.rope_scaling_factor)
            if scaling_factor >= 2:
                if "vicuna" in cfg_pretrained._name_or_path.lower():
                    print(float(scaling_factor))
                    overwrite_config["rope_scaling"] = {"factor": float(scaling_factor), "type": "linear"}
                overwrite_config["max_sequence_length"] = 4096 * scaling_factor
                overwrite_config["tokenizer_model_max_length"] = 4096 * scaling_factor

        tokenizer, model, image_processor, context_len = load_pretrained_model(args.model_path, args.model_base, model_name, load_8bit=args.load_8bit, overwrite_config=overwrite_config, device_map=args.device)

    ## 处理args、config、path等
    if getattr(model.config, "force_sample", None) is not None:
        args.force_sample = model.config.force_sample
    else:
        args.force_sample = False
    if getattr(model.config, "add_time_instruction", None) is not None:
        args.add_time_instruction = model.config.add_time_instruction
    else:
        args.add_time_instruction = False
    args.tokenizer = tokenizer
    args.image_processor = image_processor
    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_mode]
    # combine args and model.config
    tmp_args = copy.deepcopy(vars(args))
    tmp_args.update(vars(model.config))
    data_args = DataArgs(**tmp_args)

    # 输入文件
    input_file = args.input_file
    list_data_dict = json.load(open(input_file, "r"))

    # 输出文件
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    answers_file = os.path.join(args.output_dir, f"{args.output_name}.json")
    ans_file = open(answers_file, "a")

    ## 模型推理
    bs = args.batch_size
    unused_args = ["prompts", "sources", "tokens_num"]
    sep = ""
    ans_file.write("[")
    num_samples = min(len(list_data_dict), 2000)
    for i in tqdm(range(0, num_samples, bs)):
        batch_range = (i, min(i+bs, num_samples)) # 为什么第三个推理占很大显存？多图，且每张图很大。为什么Audio第一个feature是Nan，且这么慢
        instances = [preprocess_prompt_to_input(list_data_dict, j, data_args) for j in range(*batch_range)]
        batch_input = preprocess_input_to_batch(instances, tokenizer)
        batch_input = convert_data_dtype_device(batch_input, dtype=model.dtype, device=model.device)
        for arg in unused_args:
            del batch_input[arg]

        with torch.inference_mode():
            output_ids, _ = model.generate(**batch_input, do_sample=False, temperature=0.5, max_new_tokens=1024, num_beams=1, use_cache=True)
            # output_ids = model.generate(inputs=input_ids, images=images, image_sizes=image_sizes, audios=audios, audio_srs=audio_srs, attention_mask=attention_mask, modalities=modalities, do_sample=False, temperature=0.0, max_new_tokens=1024, top_p=0.1, num_beams=1, use_cache=True, stopping_criteria=[stopping_criteria])

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        
        for j in range(*batch_range):
            outputs = outputs.strip()
        
            # sample_set = copy.deepcopy(instances[j-i]["source"])
            # sample_set['id'] = instances[j-i]["source"]['id']
            # sample_set['response'] = outputs
            # sample_set['model'] = model_name
            sample_set = {
                "id": instances[j-i]["source"]["id"],
                "question": instances[j-i]["source"]["conversations"][0]["value"],
                "pred": outputs,
                "gt": instances[j-i]["source"]["gt_answer"],
                "model": model_name,
            }
            print(f"Question: {sample_set['question']}\n")
            print(f"Response: {sample_set['pred']}\n")
            print(f"GT: {sample_set['gt']}\n")
            ans_file.write(sep+ json.dumps(sample_set, ensure_ascii=False))
            ans_file.flush()
        sep = ",\n"
    ans_file.write("]")
    ans_file.flush()
    ans_file.close()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)