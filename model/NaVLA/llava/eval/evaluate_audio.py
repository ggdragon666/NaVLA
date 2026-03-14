import argparse
import torch
import json
import os
import math
import cv2
import base64
import numpy as np
import multiprocessing
# import evaluate

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_AUDIO_TOKEN
from llava import conversation as conversation_lib
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.utils import process_video_with_decord, process_audio
from llava.mm_utils import process_anyres_image, tokenizer_multimodal_token, get_model_name_from_path, KeywordsStoppingCriteria
from llava.model.language_model.navla import NaVLAForCausalLM
from llava.train.train import preprocess_v1
from tqdm import tqdm
from decord import VideoReader, cpu
from transformers import AutoConfig
from PIL import Image

def parse_args():
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser()

    # Define the command-line arguments
    ## TODO: 用一个文件表示data，代替video_path、audio_path、reverb_path、prompt
    parser.add_argument("--question_file", type=str, default="question.jsonl")
    parser.add_argument("--answers_file", type=str, default="answer.jsonl")
    parser.add_argument("--reference_file", type=str, default="")

    parser.add_argument("--model_path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--device", default=['cuda:1', 'cuda:0'], required=False, nargs='+')  # 支持多个设备

    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)

    parser.add_argument("--conv_mode", type=str, default="v1")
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
    parser.add_argument("--frames_upbound", type=int, default=32)
    parser.add_argument("--add_time_instruction", type=str, default=False)
    parser.add_argument("--force_sample", type=lambda x: (str(x).lower() == 'true'), default=False)
    return parser.parse_args()

def preprocess_video(video_path, image_processor, args):
    video, video_time, frame_time, num_frames_to_sample = process_video_with_decord(video_path, args)
    time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {len(video[0])} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
    video_size = video[0].size
    video = image_processor.preprocess(video, return_tensors="pt")["pixel_values"]
    return (video, video_size, "video"), time_instruciton

def preprocess_audio(audio_path, reverb_path=None, audio_path2=None, reverb_path2=None, args=None):
    audio, audio_sr = process_audio(audio_path, reverb_path, audio_path2, reverb_path2, args)
    return (audio, audio_sr, "audio")

def preprocess_prompt_v1(prompt, model, tokenizer, video=None, audio=None, time_instruction=None, args=None):
    source = [
        {
            "from": "human",
            "value": prompt
        },
        {
            "from": "gpt",
            "value": None
        }
    ]
    sources = [source]
    results = preprocess_v1(sources, tokenizer, False, True)
    input_ids = results[0]["input_ids"]
    labels = results[0]["labels"]
    attention_mask=input_ids.ne(tokenizer.pad_token_id).long()

    conv = conversation_lib.conv_templates[args.conv_mode].copy()
    stop_str = conv.sep if conv.sep_style != conversation_lib.SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
    return prompt, input_ids, attention_mask, stopping_criteria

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

    conv = conversation_lib.conv_templates[args.conv_mode].copy()
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_multimodal_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).cuda()
    attention_mask=input_ids.ne(tokenizer.pad_token_id).long()
    # labels = copy.deepcopy(input_ids)
    # tokenized_len = len(tokenizer_multimodal_token(conv[0]["value"], tokenizer))
    # labels[:tokenized_len] = IGNORE_INDEX

    stop_str = conv.sep if conv.sep_style != conversation_lib.SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
    return prompt, input_ids, attention_mask, stopping_criteria

def eval_model(args, chunk_idx, device=None):
    """
    Run inference on ActivityNet QA DataSet using the Video-ChatGPT model.

    Args:
        args: Command-line arguments.
    """
    ## 初始化模型
    if "gpt4v" != args.model_path:
        model_name = get_model_name_from_path(args.model_path)
        # Set model configuration parameters if they exist
        if args.overwrite == True:
            overwrite_config = {}
            overwrite_config["mm_spatial_pool_mode"] = args.mm_spatial_pool_mode
            overwrite_config["mm_spatial_pool_stride"] = args.mm_spatial_pool_stride
            overwrite_config["mm_newline_position"] = args.mm_newline_position

            cfg_pretrained = AutoConfig.from_pretrained(args.model_path)

            # import pdb;pdb.set_trace()
            if "qwen" not in args.model_path.lower():
                if "224" in cfg_pretrained.mm_vision_tower:
                    # suppose the length of text tokens is around 1000, from bo's report
                    least_token_number = args.for_get_frames_num*(16//args.mm_spatial_pool_stride)**2 + 1000
                else:
                    least_token_number = args.for_get_frames_num*(24//args.mm_spatial_pool_stride)**2 + 1000 ## 24=336/14；每frame需要12*12个token

                scaling_factor = math.ceil(least_token_number/4096)
                if scaling_factor >= 2:
                    if "vicuna" in cfg_pretrained._name_or_path.lower():
                        print(float(scaling_factor))
                        overwrite_config["rope_scaling"] = {"factor": float(scaling_factor), "type": "linear"}
                    overwrite_config["max_sequence_length"] = 4096 * scaling_factor
                    overwrite_config["tokenizer_model_max_length"] = 4096 * scaling_factor

            tokenizer, model, image_processor, context_len = load_pretrained_model(args.model_path, args.model_base, model_name, load_8bit=args.load_8bit, overwrite_config=overwrite_config)
        else:
            tokenizer, model, image_processor, context_len = load_pretrained_model(args.model_path, args.model_base, model_name, device_map=args.device if device is None else device)

    ## 处理args、config、path等
    if getattr(model.config, "force_sample", None) is not None:
        args.force_sample = model.config.force_sample
    else:
        args.force_sample = False
    if getattr(model.config, "add_time_instruction", None) is not None:
        args.add_time_instruction = model.config.add_time_instruction
    else:
        args.add_time_instruction = False
    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_mode]
        
    questions = json.load(open(args.question_file, 'r'))
    # shuffle questions
    np.random.shuffle(questions)
    if args.reference_file:
        reference_ids = [q["id"] for q in json.load(open(args.reference_file, 'r'))]
        questions = [q for q in questions if q["id"] in reference_ids]
    os.makedirs(os.path.dirname(args.answers_file), exist_ok=True)
    ans_file = open(args.answers_file, "w")
    ans_file.write("[\n")

    ## handle audio
    questions = questions[:1000]
    questions_chunk = questions[chunk_idx::args.num_chunks]
    for sample in tqdm(questions_chunk):
        idx = sample["id"]
        audio_path = os.path.join("../../data/Audio", sample["audio"])
        if audio_path is None or not os.path.exists(audio_path):
            continue
        question = sample["conversations"][0]["value"] if args.prompt is None else args.prompt
        gt_answer = sample["conversations"][1]["value"]
        
        # try:
        if True:
            audio = preprocess_audio(audio_path, args=args)
            # if args.conv_mode == "v1":
            #     prompt, input_ids, attention_mask, stopping_criteria = preprocess_prompt_v1(question, model, tokenizer, audio=audio, args=args)
            # else:
            prompt, input_ids, attention_mask, stopping_criteria = preprocess_prompt(question, model, tokenizer, audio=audio, args=args)
            input_ids = input_ids.to(device=model.device)
            attention_mask = attention_mask.to(device=model.device)
            
            audios = [audio[0].to(dtype=model.dtype, device=model.device)]
            audio_srs = [audio[1]]
            modalities = [(audio[2])]

            images = [torch.zeros(1, 3, 336, 336).to(dtype=model.dtype, device=model.device)]
            image_sizes = [(336,336)]

            with torch.inference_mode():
                output_ids = model.generate(inputs=input_ids, images=images, image_sizes=image_sizes, audios=audios, audio_srs=audio_srs, attention_mask=attention_mask, modalities=modalities, do_sample=False, temperature=0.0, max_new_tokens=1024, top_p=0.1, num_beams=1, use_cache=True, stopping_criteria=[stopping_criteria])

            outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

            data = {
                "id": idx,
                "question": prompt,
                "answer": outputs,
                "gt_answer": gt_answer,
                "model_id": model_name,
                "audio": audio_path
            }
        # except Exception as e:
        #     print(f"Error processing question {idx}: {e}")
        #     data = {
        #         "id": idx,
        #         "question": question,
        #         "answer": "",
        #         "gt_answer": "",
        #         "model_id": model_name,
        #         "audio": audio_path
        #     }

        ans_file.seek(0, os.SEEK_END) # move file pointer to the end
        ans_file.write(json.dumps(data) + ",\n")
        ans_file.flush()

    ans_file.write("]\n")
    ans_file.close()


if __name__ == "__main__":
    args = parse_args()
    # eval_model(args)

    # 获取设备列表
    devices = args.device
    num_devices = len(devices)

    # 遍历所有块并分配设备
    tasks = []
    multiprocessing.set_start_method('spawn', force=True) # CUDA需要spawn模式
    for chunk_idx in range(args.num_chunks):
        # 设置当前任务的chunk_idx
        args.chunk_idx = chunk_idx
        
        # 使用取余法循环分配设备
        device = devices[chunk_idx % num_devices]

        # 启动进程，调用eval_model并传入设备
        process = multiprocessing.Process(target=eval_model, args=(args, chunk_idx, device))
        tasks.append(process)

    # 启动所有进程
    for task in tasks:
        task.start()

    # 等待所有进程完成
    for task in tasks:
        task.join()
    # compute_metric("~/NaVLA/tmp/outputs/eval.json")