import os
import re
import copy
import time
import torch
import random
import json
import yaml
import math
import numpy as np
import transformers
from PIL import Image, ImageFile
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List

from torch.utils.data import Dataset
from llava.text_utils import *
from llava.utils import rank0_print, process_video_with_pyav, process_video_with_decord, process_video_frames, process_audio, rank_print
from llava.mm_utils import process_highres_image, process_anyres_image, process_highres_image_crop_split, tokenizer_image_token, tokenizer_multimodal_token
from llava.constants import IGNORE_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IMAGE_TOKEN_INDEX

ImageFile.LOAD_TRUNCATED_IMAGES = True

class LazySupervisedDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, data_args):
        super(LazySupervisedDataset, self).__init__()
        self.tokenizer = tokenizer
        self.list_data_dict = []

        # Handle multiple JSON files specified in the data_path
        if "{" in data_path and "}" in data_path:  ## "path/to/data_{train,val,test}.json" → ["path/to/data_train.json", "path/to/data_val.json", "path/to/data_test.json"]
            base_path, file_pattern = re.match(r"^(.*)\{(.*)\}\.json$", data_path).groups()
            file_names = file_pattern.split(",")
            rank0_print(f"Loading {file_names} from {base_path}")
            data_args.dataset_paths = []
            for file_name in file_names:
                data_args.dataset_paths.append(f"{base_path}{file_name}.json")
                full_path = f"{base_path}{file_name}.json"
                rank0_print(f"Loading {full_path}")
                with open(full_path, "r") as file:
                    cur_data_dict = json.load(file)
                    rank0_print(f"Loaded {len(cur_data_dict)} samples from {full_path}")
                    self.list_data_dict.extend(cur_data_dict)
        elif data_path.endswith(".yaml"):
            with open(data_path, "r") as file:
                yaml_data = yaml.safe_load(file)
                datasets = yaml_data.get("datasets")
                # file should be in the format of:
                # datasets:
                #   - json_path: xxxx1.json
                #     sampling_strategy: first:1000
                #   - json_path: xxxx2.json
                #     sampling_strategy: end:3000
                #   - json_path: xxxx3.json
                #     sampling_strategy: random:999
                data_args.dataset_paths = [dataset.get("json_path") for dataset in datasets]
                for dataset in datasets:
                    json_path = dataset.get("json_path")
                    sampling_strategy = dataset.get("sampling_strategy", "all")
                    sampling_number = None

                    rank0_print(f"Loading {json_path} with {sampling_strategy} sampling strategy")

                    if json_path.endswith(".jsonl"):
                        cur_data_dict = []
                        with open(json_path, "r") as json_file:
                            for line in json_file:
                                cur_data_dict.append(json.loads(line.strip()))
                    elif json_path.endswith(".json"):
                        with open(json_path, "r") as json_file:
                            cur_data_dict = json.load(json_file)
                    else:
                        raise ValueError(f"Unsupported file type: {json_path}")

                    if ":" in sampling_strategy:
                        sampling_strategy, sampling_number = sampling_strategy.split(":")
                        if "%" in sampling_number:
                            sampling_number = math.ceil(int(sampling_number.split("%")[0]) * len(cur_data_dict) / 100)
                        else:
                            sampling_number = int(sampling_number)

                    # Apply the sampling strategy
                    if sampling_strategy == "first" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[:sampling_number]
                    elif sampling_strategy == "end" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[-sampling_number:]
                    elif sampling_strategy == "random" and sampling_number is not None:
                        random.shuffle(cur_data_dict)
                        cur_data_dict = cur_data_dict[:sampling_number]

                    rank0_print(f"Loaded {len(cur_data_dict)} samples from {json_path}")
                    self.list_data_dict.extend(cur_data_dict)
        else:
            data_args.dataset_paths = [data_path]
            rank0_print(f"Loading {data_path}")
            with open(data_path, "r") as file:
                cur_data_dict = json.load(file)
                rank0_print(f"Loaded {len(cur_data_dict)} samples from {data_path}")
                self.list_data_dict.extend(cur_data_dict)

        rank0_print(f"Loaded {len(self.list_data_dict)} samples from {data_path}")
        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.list_data_dict = self.list_data_dict[::2]

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(sum(len(conv["value"].split()) for conv in sample["conversations"]) + img_tokens)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv["value"].split()) for conv in sample["conversations"])
            assert cur_len > 0, f"Conversation length is 0 for {sample}"
            if "image" in sample or "video" in sample or self.data_args.early_mix_text:
                length_list.append(cur_len)
            else:
                length_list.append(-cur_len)
        return length_list

    def process_image(self, image_file, overwrite_image_aspect_ratio=None): ## 根据不同的策略对图片进行预处理，再做CLIP预处理
        image_folder = self.data_args.image_folder
        processor = self.data_args.image_processor
        # print(f"\n\nInspecting the image path, folder = {image_folder}, image={image_file}\n\n")
        try:
            image = Image.open(os.path.join(image_folder, image_file)).convert("RGB")
        except Exception as exn:
            print(f"Failed to open image {image_file}. Exception:", exn)
            raise exn

        image_size = image.size
        image_aspect_ratio = self.data_args.image_aspect_ratio
        if overwrite_image_aspect_ratio is not None:
            image_aspect_ratio = overwrite_image_aspect_ratio
        if image_aspect_ratio == "highres":
            image = process_highres_image(image, self.data_args.image_processor, self.data_args.image_grid_pinpoints)
        elif image_aspect_ratio == "anyres" or "anyres_max" in image_aspect_ratio:
            image = process_anyres_image(image, self.data_args.image_processor, self.data_args.image_grid_pinpoints)
        elif image_aspect_ratio == "crop_split":
            image = process_highres_image_crop_split(image, self.data_args)
        elif image_aspect_ratio == "pad":

            def expand2square(pil_img, background_color):
                width, height = pil_img.size
                if width == height:
                    return pil_img
                elif width > height:
                    result = Image.new(pil_img.mode, (width, width), background_color)
                    result.paste(pil_img, (0, (width - height) // 2))
                    return result
                else:
                    result = Image.new(pil_img.mode, (height, height), background_color)
                    result.paste(pil_img, ((height - width) // 2, 0))
                    return result

            image = expand2square(image, tuple(int(x * 255) for x in processor.image_mean))
            image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
        else:
            image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
        return image, image_size, "image"

    def estimate_tokens_and_resample_video(self, input_ids, image, video, audio):
        # estimate
        tokens_num_estimated = input_ids.shape[-1]
        if image is not None:
            tokens_num_estimated += len(image) * 577

        if audio is not None:
            tokens_num_estimated += 1

        if video is None:
            return (tokens_num_estimated, tokens_num_estimated)

        calculate_vid_tokens = lambda frames_num: sum([72 if i % 4 == 0 else 21 for i in range(frames_num)])
        video_token_count = calculate_vid_tokens(video[0][0].shape[0])
        tokens_num_estimated += video_token_count

        # resample < v6
        if tokens_num_estimated > self.tokenizer.model_max_length:
            vid = video[0][0]  # shape: [#frames, 3, 336, 336]
            
            # 计算需要保留的帧数
            max_video_tokens = self.tokenizer.model_max_length - (tokens_num_estimated - video_token_count)
            frames_to_keep = min(len(vid), max_video_tokens // (72 + 3 * 21) * 4)

            # 使用 np.linspace 对视频帧进行均匀重采样
            uniform_sampled_frames = np.linspace(0, len(vid) - 1, frames_to_keep, dtype=int)
            vid_resampled = vid[uniform_sampled_frames]
            # vid_resampled = vid[-frames_to_keep:]  # 取最后的 frames_to_keep 帧 v3
            video[0] = (vid_resampled, video[0][1], video[0][2])
            return (tokens_num_estimated, tokens_num_estimated - video_token_count + calculate_vid_tokens(vid_resampled.shape[0]))

        return (tokens_num_estimated, tokens_num_estimated)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        # TODO: define number of retries somewhere else
        num_base_retries = 3
        num_final_retries = 300

        # try the current sample first
        for attempt_idx in range(num_base_retries):
            try:
                sample = self._get_item(i)
                return sample
            except Exception as e:
                # sleep 1s in case it is a cloud disk issue
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                time.sleep(1)

        # try other samples, in case it is file corruption issue
        for attempt_idx in range(num_base_retries):
            try:
                # next_index = min(i + 1, len(self.list_data_dict) - 1)
                next_index = random.choice(range(len(self.list_data_dict)))
                sample = self._get_item(next_index)
                return sample
            except Exception as e:
                # no need to sleep
                print(f"[Try other #{attempt_idx}] Failed to fetch sample {next_index}. Exception:", e)
                pass

        try:
            sample = self._get_item(i)
            return sample
        except Exception as e:
            raise e

    def _get_item(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i] ## json里的一个sample
        # rank_print(f"Try to Process sample {i} {sources['video']}")
        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

        ## 读取模态数据，预处理
        start_time = time.time()
        image, video, audio = None, None, None
        if "image" in sources[0]: ## 单图 + 多图 预处理
            key = "image"
            image_file = self.list_data_dict[i]["image"]
            if type(image_file) is list:  ## 单图预处理，根据不同策略
                image = [self.process_image(f) for f in image_file]
                # Handling multi images
                # overwrite to process with simple pad 
                if len(image_file) > 1:   ## 多图预处理，统一用pad
                    image = [self.process_image(f, "pad") for f in image_file]
                    image = [[im[0], im[1], "image"] for im in image]
            else:
                image = [self.process_image(image_file)]
            # sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
        if "video" in sources[0]:
            key = "video"
            video_file = self.list_data_dict[i]["video"]
            video_folder = self.data_args.video_folder
            if isinstance(video_file, list): ## 帧序列形式： frame1.png, frame2, frame3, ...
                try:
                    frame_file_list = [os.path.join(video_folder, frame_file) for frame_file in video_file]
                    video, video_size, num_frames = process_video_frames(frame_file_list, self.data_args)
                    processor = self.data_args.image_processor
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
                    if "shareVideoGPTV" in video_file:
                        frame_files = [os.path.join(video_file, f) for f in os.listdir(video_file) if os.path.isfile(os.path.join(video_file, f))]
                        frame_files.sort()  # Ensure the frames are sorted if they are named sequentially

                        # TODO: Hard CODE: Determine the indices for uniformly sampling 10 frames
                        if self.data_args.force_sample:
                            num_frames_to_sample = self.data_args.frames_upbound
                        else:
                            num_frames_to_sample = 10

                        avg_fps = 2
                        
                        total_frames = len(frame_files)
                        sampled_indices = np.linspace(0, total_frames - 1, num_frames_to_sample, dtype=int)


                        frame_time = [i/2 for i in sampled_indices]
                        frame_time = ",".join([f"{i:.2f}s" for i in frame_time])

                        video_time = total_frames / avg_fps

                        # Read and store the sampled frames
                        video = []
                        for idx in sampled_indices:
                            frame_path = frame_files[idx]
                            try:
                                with Image.open(frame_path) as img:
                                    frame = img.convert("RGB")
                                    video.append(frame)
                            except IOError:
                                print(f"Failed to read frame at path: {frame_path}")
                    else:
                        video, video_time, frame_time, num_frames_to_sample = process_video_with_decord(video_file, self.data_args)

                    processor = self.data_args.image_processor
                    video = processor.preprocess(video, return_tensors="pt")["pixel_values"] ## [#frames, H, W, 3] → [#frames, 3, 336, 336]
                    if self.data_args.add_time_instruction:
                        time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {num_frames_to_sample} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
                        sources[0]["conversations"][0]["value"] = f'{DEFAULT_IMAGE_TOKEN}\n{time_instruciton}\n{sources[0]["conversations"][0]["value"].replace(DEFAULT_IMAGE_TOKEN, "")}'
                    video = [(video, video[0].size, "video")]
                    # sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
                    # print(sources)
                except Exception as e:
                    print(f"Error: {e}")
                    print(f"Failed to read video file: {video_file}")
                # return self._get_item(i + 1)
        if "audio" in sources[0]:
            key = "audio"
            # 单声源：立体声音频：audio； 单声道音频：audio； 单声道音频+混响：audio, reverb
            # 双声源：立体声音频：audio, audio2； 单声道音频+混响：audio, reverb, audio2, reverb2
            audio_folder = getattr(self.data_args, "audio_folder", "")
            reverb_folder = getattr(self.data_args, "reverb_folder", audio_folder)
            audio_file = os.path.join(audio_folder, self.list_data_dict[i]["audio"])
            reverb_file = self.list_data_dict[i].get("reverb", None) ## TODO: check
            if reverb_file is not None:
                reverb_file = os.path.join(reverb_folder, reverb_file)
            audio_file2 = self.list_data_dict[i].get("audio2", None)
            if audio_file2 is not None:
                audio_file2 = os.path.join(audio_folder, audio_file2)
            reverb_file2 = self.list_data_dict[i].get("reverb2", None)
            if reverb_file2 is not None:
                reverb_file2 = os.path.join(reverb_folder, reverb_file2)
            if not os.path.exists(audio_file):
                print("File {} not exist!".format(audio_file))
            try:
                audio, audio_sr = process_audio(audio_file, reverb_file, audio_file2, reverb_file2) ## TODO: check
                audio = [(audio, audio_sr, "audio")]
                # sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
            except Exception as e:
                print(f"Error: {e}")
                print(f"Failed to read audio file: {audio_file}")
                raise e
                # return self._get_item(i + 1)
        if "action" in sources[0]:
            key = "action"
            action = self.list_data_dict[i]["action"]
            action = [4 if a==6 else a for a in action]  ## subtask_stop: 6 → 4。 remove look up and look down
            action = torch.tensor(action, dtype=torch.float32)

        ## 预处理对话
        is_multi_modal = any(modality in sources[0] for modality in ["image", "video", "audio"])
        if is_multi_modal:
            sources = preprocess_multimodal(copy.deepcopy([e["conversations"] for e in sources]), self.data_args)
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])

        ## 按照LLM conversation模板预处理，并tokenize
        has_image = ("image" in self.list_data_dict[i]) or ("video" in self.list_data_dict[i])
        has_audio = "audio" in self.list_data_dict[i]
        data_dict = preprocess(sources, self.tokenizer, has_image=has_image, has_audio=has_audio)

        if "prompt" in data_dict:
            prompt = data_dict["prompt"]
        else:
            prompt = None

        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

        # 超过上下文窗口，重采样视频。 TODO: now is hard code, change to variable
        tokens_num = self.estimate_tokens_and_resample_video(data_dict["input_ids"], image, video, audio)
        data_dict["tokens_num"] = tokens_num

        ## 返回data_dict里加上相应的模态数据，没有的要hack，保证batch长度
        ## TODO: 修改，考虑一个instance有多个modality的情况，不是用elif了。
        # image exist in the data
        if "image" in self.list_data_dict[i]:
            data_dict["image"] = image
        elif self.data_args.is_multimodal:
            ## image/video/audio does not exist in the data, but the model is multimodal, just add a dummy image/audio
            crop_size = self.data_args.image_processor.crop_size
            data_dict["image"] = [
                (torch.zeros(1, 3, crop_size["height"], crop_size["width"]), (crop_size["width"], crop_size["height"]), "text"),
            ]
        if "video" in self.list_data_dict[i]:
            data_dict["video"] = video ## TODO: 改成"video"?
        elif self.data_args.is_multimodal:
            ## image/video/audio does not exist in the data, but the model is multimodal, just add a dummy image/audio
            crop_size = self.data_args.image_processor.crop_size
            data_dict["video"] = [
                (torch.zeros(1, 3, crop_size["height"], crop_size["width"]), (crop_size["width"], crop_size["height"]), "text"),
            ]
        if "audio" in self.list_data_dict[i]:
            data_dict["audio"] = audio
        elif self.data_args.is_multimodal:
            data_dict["audio"] = [((torch.zeros(1, 44100*7), torch.zeros(2, 32000*10)), (44100, 32000), "text")]  ## 32000 * 10s
        if "action" in self.list_data_dict[i]:
            data_dict["action"] = action
        # prompt exist in the data
        if prompt is not None:
            data_dict["prompt"] = prompt

        data_dict["id"] = self.list_data_dict[i].get("id", i)
        data_dict["source"] = self.list_data_dict[i] ## for debug
        end_time = time.time()
        # rank_print(f"Taking {end_time - start_time:.2f}s to process sample {i}: {self.list_data_dict[i]['id']}")
        return data_dict


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def pad_sequence(self, input_ids, batch_first, padding_value):  ## 把n个input_id pad成相同的长度: [torch.Size(234), torch.Size(464)] → torch.Size([2, 464])
        if self.tokenizer.padding_side == "left":
            input_ids = [torch.flip(_input_ids, [0]) for _input_ids in input_ids]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=batch_first, padding_value=padding_value)
        if self.tokenizer.padding_side == "left":
            input_ids = torch.flip(input_ids, [1])
        return input_ids

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]: ## 转成batch的形式：[{}, {}, ...] → {[], [], ...}
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        # input_ids, labels, ids = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels", "id"))
        input_ids = [_input_ids[: self.tokenizer.model_max_length] for _input_ids in input_ids]
        labels = [_labels[: self.tokenizer.model_max_length] for _labels in labels]
        if self.tokenizer.pad_token_id is None:
            # self.tokenizer.pad_token_id = self.tokenizer.eos_token_id  # FIXME: this could only be triggered for llama3 model.
            self.tokenizer.pad_token_id = 0 # This gets the best result. Don't know why.
        input_ids = self.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = self.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        batch = dict(input_ids=input_ids, labels=labels.long() if labels.dtype == torch.int32 else labels, attention_mask=input_ids.ne(self.tokenizer.pad_token_id))
        # batch = dict(input_ids=input_ids, labels=labels, attention_mask=input_ids.ne(self.tokenizer.pad_token_id), ids=ids)

         ## TODO: 还要修改，考虑一个instance有多个modality的情况
        images, image_sizes = [], []
        videos, video_sizes = [], []
        audios, audio_srs = [], []
        modalities = []
        for instance in instances:
            modality = []
            if "image" in instance:
                im_list = instance["image"] ## 不知道为什么get_item里要加list，实际上就是一个长度为1的列表，元素为torch.Size([#frames, 3, 336, 336])。FIXME: 1.3 DEBUG看看,包括下面
                for im in im_list:
                    images.append(im[0])
                    image_sizes.append(im[1])
                    modality.append(im[2])
                # images.append(torch.stack([im[0] for im in im_list], dim=0))
                # images.append(instance["image"][0][0])
                # image_sizes.append(instance["image"][0][1])
                # modality.append(instance["image"][0][2])
                
                # if all(x is not None and x.shape == images[0].shape for x in images):
                    # Image: (N, P, C, H, W)
                    # Video: (N, F, C, H, W)
                #     batch["images"] = torch.stack(images)
                # else:
            if "video" in instance:
                video_list = instance["video"]
                for video in video_list:
                    videos.append(video[0])
                    video_sizes.append(video[1])
                    modality.append(video[2])
            if "audio" in instance:
                audios.append(instance["audio"][0][0]) ## FIXME: debug and check
                audio_srs.append(instance["audio"][0][1])
                if isinstance(modality[0], list):
                    for m in modality:
                        m.append(instance["audio"][0][2])
                else:
                    modality.append(instance["audio"][0][2])
                # batch["audios"] = [audio[0] for audio in audios]
                # batch["audio_srs"] = [audio[1] for audio in audios]
            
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

        return batch


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer, data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervisedDataset(tokenizer=tokenizer, data_path=data_args.data_path, data_args=data_args)
    val_dataset = LazySupervisedDataset(tokenizer=tokenizer, data_path=data_args.val_data_path, data_args=data_args)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=val_dataset, data_collator=data_collator)
